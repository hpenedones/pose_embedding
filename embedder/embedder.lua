require 'torch'
require 'nn'

basepath='/idiap/home/hpenedo/source/twoplusone/'   -- absolute paths needed to run in sge grid
--basepath='/Users/hpenedones/source/twoplusone/'   

dofile(basepath .. '/includes/training_hacks.lua')  -- tricks to speed up gradient descent
dofile(basepath .. '/includes/utilities.lua')
dofile(basepath .. '/includes/dataset.lua')
dofile(basepath .. '/includes/DiscreteInterval.lua')
dofile(basepath .. '/includes/CmdLine.lua')

-- here we set up the architecture of the neural network
function create_embedder(arch, K, M, nb_features)

   assert(arch >= 1 and arch <=3)	
   local embedder = nn.Sequential()                           -- input   96x96x1        
   ------------------------------------------------------------------------------------------------                                            
    if (arch == 1) then
	embedder:add(nn.Reshape(96*96))
	embedder:add(nn.Linear(96*96, nb_features))
   elseif (arch == 2) then
	embedder:add(nn.Reshape(96*96))
	embedder:add(nn.Linear(96*96, K))
	embedder:add(nn.HardTanh())
	embedder:add(nn.Linear(K, nb_features))
   elseif (arch == 3) then
	embedder:add(nn.SpatialConvolution(1,K,6,6,2,2))           -- becomes 46x46xK (a pixel will be lost)
   	embedder:add(nn.HardTanh())
   	embedder:add(nn.SpatialConvolution(K,M,6,6,2,2))           -- becomes 21x21xM
	embedder:add(nn.HardTanh())
   	embedder:add(nn.Reshape(21*21*M))   
   	embedder:add(nn.Linear(21*21*M, nb_features))   
   end
 
  local parallel_networks = nn.ParallelTable()
  parallel_networks:add(embedder)
  parallel_networks:add(embedder:clone('bias', 'weight'))

  return parallel_networks
end


function create_classifier(feature_extractor, nb_features, H, nb_classes)
	local classifier = nn.Sequential()

	classifier:add(feature_extractor)
	classifier:add(nn.HardTanh())
	classifier:add(nn.Linear(nb_features, H))
	classifier:add(nn.HardTanh())
	classifier:add(nn.Linear(H, nb_classes))
	classifier:add(nn.LogSoftMax())

	return classifier
end



function has_similar_pose(a, b)

	local abs_azim_diff = math.abs(a.azimuth - b.azimuth)
	local azim_diff = math.min(abs_azim_diff, 360- abs_azim_diff)
	
	local abs_elv_diff = math.abs(a.elevation - b.elevation)
	local elv_diff = math.min(abs_elv_diff, 360- abs_elv_diff)
	
	if( azim_diff <= 20 and elv_diff <= 10) then
		return true	
	end

	return false

end

do

-- data_holder 
local a_img = torch.Tensor(96,96,1)

function sample_classification_example(dataset)

   local object_index = dataset:getRandomPartIndex()
   local a = dataset:sampleFromPart(object_index)

   a_img:copy(a.data)

   local example = { inputs = a_img, label = a.category}
  
  return example
end

end


do

-- these are data_holders 
local a_img = torch.Tensor(96,96,1)
local b_img = torch.Tensor(96,96,1)

function sample_embedd_example(dataset)

   local object_index = dataset:getRandomPartIndex()
   local a = dataset:sampleFromPart(object_index)
   local b = nil 
  
   local label = -1 + 2*(random.random() % 2 ) 
   if label == 1 then
	repeat
		b = dataset:sampleFromPart(object_index)
	until  has_similar_pose(a,b)
   else
         local other_object = DiscreteInterval.get_different_bin(nil, object_index, 0, #dataset)
         b = dataset:sampleFromPart(other_object)
  end

   a_img:copy(a.data)
   b_img:copy(b.data)

   local example = { inputs = {a_img, b_img}, label = label}
  
  return example
end

end

function run_embedding_batch( network, dataset, criterion, learning_rate, nb_iterations, run_backward)

  local loss = 0

  for it=1,nb_iterations do

      local example = sample_embedd_example(dataset)
      network:forward(example.inputs)    
      local sample_loss = criterion:forward( network.output, example.label)
      loss = loss + sample_loss
     
      if (run_backward) then 
      	local gradients = criterion:backward(network.output, example.label)
     	network:zeroGradParameters()
      	network:backward(example.inputs, gradients)
      	network:updateParameters(learning_rate)
      end
   end
   return loss/nb_iterations
end

function train_embedder(network, train_dataset, valid_dataset, params)
   
   print( "Training embedder..." )

   local criterion_embedd =  nn.L1HingeEmbeddingCriterion() -- math.sqrt(params.nb_features))  
   
   local loss_train,  loss_valid
   
   for epoch=1,params.nb_epochs do
      
      loss_train = run_embedding_batch( network, train_dataset, criterion_embedd, params.learning_rate, params.train_epoch_size, true)

      if ( epoch % params.valid_freq == 1) then
	 loss_valid = run_embedding_batch( network, valid_dataset, criterion_embedd, params.learning_rate, params.train_epoch_size, false)
   save_to_disk(network:get(1), params.output_folder .. params.embedder_filename)
      end
      
      print ("TRAIN", epoch, loss_train , loss_valid)
      
   end    
  

end

function run_classification_batch( network, dataset, criterion, learning_rate, nb_iterations, run_backward)

  local loss , mistakes = 0, 0	

  for it=1,nb_iterations do

      local example = sample_classification_example(dataset)
      network:forward(example.inputs)    
      local sample_loss = criterion:forward( network.output, example.label)
      loss = loss + sample_loss
     

      local response, prediction = lab.max(network.output) 

      if ( prediction[1] ~= example.label ) then
	      mistakes = mistakes + 1
      end

      if (run_backward) then 
      	local gradients = criterion:backward(network.output, example.label)
     	network:zeroGradParameters()
      	network:backward(example.inputs, gradients)
      	network:updateParameters(learning_rate)
      end
   end
   return loss/nb_iterations, mistakes/nb_iterations
end

function train_classifier(network, train_dataset, valid_dataset, params)
   
   print( "Training classifier.." )

   local criterion_class =  nn.ClassNLLCriterion() 
   
   local loss_train,  loss_valid, error_train, error_valid = 1, 1, 1, 1 
   local  min_error_valid = 1
   for epoch=1,params.nb_epochs do
      
      loss_train, error_train = run_classification_batch( network, train_dataset, criterion_class, params.learning_rate, params.train_epoch_size, true)

      if ( epoch % params.valid_freq == 1) then
	 loss_valid , error_valid= run_classification_batch( network, valid_dataset, criterion_class, params.learning_rate, params.train_epoch_size, false)
	 if ( error_valid < min_error_valid ) then 
		 save_to_disk(network, params.output_folder .. params.classifier_filename) 
		 min_error_valid = error_valid
	 end
      end
      
      print ("TRAIN", epoch, loss_train , error_train, loss_valid, error_valid)
      
   end    
  

end
-- real-time convertion from ByteTensor to Tensor and data normalization
function install_converter(dataset)

	dataset.image_buffer = torch.Tensor(96,96,1)
	local mt = {}

	function mt.__index (obj, key)

		if (key == 'data') then
			dataset.image_buffer:copy(obj.data_bytes):mul(1/255)
			dataset.image_buffer:add(dataset.shift):mul(dataset.scaling)
			return dataset.image_buffer
		end

	end

	dataset:apply( function (sample) setmetatable(sample, mt) end )

	
	dataset.scaling = 1
	dataset.shift = 0


end


function load_datasets(datasets_prefix, load_sets, normalize, leave_out_instance)

   if load_sets:sub(1,1) == "y" then 
	local dev_dataset = Dataset:load(datasets_prefix .. "train.dat")
   	train_dataset = dev_dataset:narrowByProperty( function(d) 
                                                        return d.instance ~= leave_out_instance end )	
   	valid_dataset = dev_dataset:narrowByProperty( function(d) 
                                                        return d.instance == leave_out_instance end )	
	
	train_dataset:printInfo()
	valid_dataset:printInfo()

	install_converter(train_dataset)
	install_converter(valid_dataset)
   end
   if load_sets:sub(2,2) == "y" then
	test_dataset  = Dataset:load(datasets_prefix .. "test.dat" )
   	test_dataset:printInfo()
   end


   if normalize then
	local train_data_mean = train_dataset:getMean()
   	local train_data_std  = train_dataset:getStd()	
	print(" mean = " , train_data_mean, " std = ", train_data_std )
	
	train_dataset.scaling = 1/train_data_std
	train_dataset.shift = -train_data_mean
	if (valid_dataset ~= nil) then   	
		valid_dataset.scaling = 1/train_data_std
		valid_dataset.shift = -train_data_mean
	end
	if (test_dataset ~= nil) then
		valid_dataset.scaling = 1/train_data_std
		valid_dataset.shift = -train_data_mean
	end
   end
end



function process_command_line_arguments()

 local cmd = torch.CmdLine()

   cmd:text()
   cmd:text('Arguments:')
   cmd:argument('-datasets_prefix', 'filepath prefix of the dataset files')
   cmd:argument('-output_folder', 'base folder to put results of experiments')

   cmd:text()
   cmd:text('Model parameters:')
   cmd:option('-learner', 1, '1-linear 2-mlp 3-cnn')
   cmd:option('-K', 10, 'units in hidden layer (mlp) or filters in first convolutional layer (cnn)')
   cmd:option('-M', 10, 'filters in the second convolutional layer (only for cnn)')
   cmd:option('-H', 10, 'number of hidden neurons in classifier')
   cmd:option('-nb_features', 100, 'number of features (dimension of output)')
   cmd:option('-nb_classes', 5, 'number of objects or object classes)')
   cmd:option('-embedder_type', 2, '1- random 2- learned')
 
   cmd:text()
   cmd:text('Training parameters:')
   cmd:option('-nb_epochs', 5000, 'number of training epochs')
   cmd:option('-train_epoch_size', 1000, 'number of examples in each training epoch')
   cmd:option('-valid_freq', 20, 'number of training epochs run between each validation epoch')	
   cmd:option('-learning_rate', 0.1, 'learning rate in gradient descent')	
   cmd:option('-leave_out', 5, 'instance to use for validation')	
   cmd:option('-train_classifier', false, 'train classifier')
   cmd:option('-fine_tune', false, 'update parameters of embedder during classifier training')
 
   cmd:text()
   cmd:text('Misc options:')
   cmd:option('-log_output', false, 'will log all ouputput into a file')
   cmd:option('-load_sets', 'yn', 'y/n for training-testing')
   cmd:option('-normalize', false, 'normalize data (shift mean and divide by std)')
   cmd:option('-save_images', false, 'saves images of the embedding at each epoch')
   cmd:option('-renderer', 1, '1- displays object images 2- displays pose paths')
   cmd:option('-render_freq', 10, 'number of epochs between each image rendering')
   
   cmd:option('-embedder_filename', 'embedder.dat', 'filename of embedder saved to disk')
   cmd:option('-classifier_filename', 'classifier.dat', 'filename of classifier model saved to disk')
   cmd:option('-log_filename', 'logfile.txt', 'filename of logfile saved to disk')
   cmd:option('-image_filename_prefix', 'batch_', 'prefix of filenames of images saved to disk')

   cmd:text()

   local params = cmd:parse(arg)

   params.output_folder = params.output_folder .. "/"	
   
   if (params.log_output) then 	
   	cmd:log(params.output_folder .. params.log_filename, params)
   end     

  
   if (params.save_images) then
	dofile('2dvisualizer.lua')	-- without this we can use lua instead of qlua (qt requires X server)
   end


   return params

end



function main()

  
   local params = process_command_line_arguments()
   
   load_datasets(params.datasets_prefix, params.load_sets, params.normalize, params.leave_out) 
   
   if (params.train_classifier) then 
       if params.embedder_type == 1 then 
          embedder = create_embedder(params.learner, params.K, params.M, params.nb_features):get(1)
       elseif params.embedder_type == 2 then
         embedder = load_from_disk(params.output_folder .. params.embedder_filename)
       else
           abort("unknow embedder type ")
       end
       if not params.fine_tune then 
        embedder.updateParameters = function() end
       end
       
       
     classifier = create_classifier(embedder, params.nb_features, params.H, params.nb_classes)
     train_classifier(classifier, train_dataset, valid_dataset, params)
   else
      embedder = create_embedder(params.learner, params.K, params.M, params.nb_features)
      train_embedder(embedder, train_dataset, valid_dataset, params)
   end
      
	
   

end



main()



