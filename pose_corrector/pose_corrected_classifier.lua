require 'torch'
require 'nn'
require 'gfx'
require 'imglayers'
require 'imgprocessing'

dofile('../includes/training_hacks.lua')  -- clever tricks to speed up gradient descent
dofile('../includes/utilities.lua')
dofile('../includes/dataset.lua')

dofile('DiscreteInterval.lua')
dofile('ModuloShift.lua')
dofile('LookupLinear.lua')
dofile('LookupSpatialConvolution.lua')
dofile('DistanceCriterion.lua') 
dofile('CosineMarginCriterion.lua') 


   border=8;
   img_size=80;


-- here we set up the architecture of the neural network
function create_feature_extractors()

   local g_function = nn.Sequential()                           -- input   96x96x1        
   ------------------------------------------------------------------------------------------------                                            
   g_function:add(nn.SpatialConvolution(1,K,6,6,2,2))           -- becomes 46x46xK (a pixel will be lost)
   g_function:add(nn.HardTanh())
   g_function:add(nn.SpatialConvolution(K,M,6,6,2,2))           -- becomes 21x21xM
   g_function:add(nn.HardTanh())
-- g_function:add(nn.SpatialConvolution(M, nb_features,21,21,1,1))
   g_function:add(nn.Reshape(21*21*M))   
   g_function:add(nn.Linear(21*21*M, nb_features))   

   return g_function
end

function create_full_network()

  local parallel_table = nn.ParallelTable()
  
  local feature_extractors =  create_feature_extractors(nb_features, K, M) 
  local nLookup = azimuth_bins.nb_bins*elevation_bins.nb_bins
--  local pose_corrector = nn.LookupSpatialConvolution( nLookup, nb_features, nb_features, 1, 1, 1, 1)  
  local pose_corrector = nn.LookupLinear( nLookup, nb_features, nb_features)

  parallel_table:add( feature_extractors )
  parallel_table:add( nn.Identity() )
  
  local full_net = nn.Sequential()
  full_net:add(parallel_table)
  full_net:add(pose_corrector)
  full_net:add(nn.Reshape(nb_features))  -- only makes sense during training when using a LookupSpatialConvolution 
  return full_net, feature_extractors, pose_corrector

end


do

-- re-use these three tensors at each sampling step, but keep them private to this function (closure)
local positiveA =  torch.Tensor(96, 96, 1)
local positiveB =  torch.Tensor(96, 96, 1)
local negativeC =  torch.Tensor(96, 96, 1)


function sample_example(dataset)

   local part_index = dataset:getRandomPartIndex()
   local a = dataset:sampleFromPart(part_index)
   local b = dataset:sampleFromPart(part_index)
   local c = dataset:sampleFromPart(part_index)
   
   local azm_bin_a = 1 + random.random() % azimuth_bins.nb_bins  -- apply a random offset in azimuth  
   local azm_bin_b = 1 + (azm_bin_a -1 + azimuth_bins:get_bin_diff_from_reals(a[2], b[2])) % azimuth_bins.nb_bins
   local azm_bin_c = 1 + (azm_bin_a -1 + azimuth_bins:get_bin_diff_from_reals(a[2], c[2])) % azimuth_bins.nb_bins 

   local elv_bin_a = elevation_bins:get_bin(a[3]) 
   local elv_bin_b = elevation_bins:get_bin(b[3])
   local elv_bin_c = elevation_bins:get_bin(c[3])
   
   -- generate a random wrong pose
   local perturbation = random.random() % 3

   if (perturbation == 0) then	
   	azm_bin_c = azimuth_bins:get_different_bin(azm_bin_c)
   elseif (perturbation == 1) then
	elv_bin_c = elevation_bins:get_different_bin(elv_bin_c)
   else
	local other_part = DiscreteInterval.get_different_bin(nil, part_index, 0, #dataset)
        c = dataset:sampleFromPart(other_part)
   end
 	   
   local pose_bin_a =  azimuth_bins.nb_bins*(elv_bin_a-1) + azm_bin_a
   local pose_bin_b =  azimuth_bins.nb_bins*(elv_bin_b-1) + azm_bin_b
   local pose_bin_c =  azimuth_bins.nb_bins*(elv_bin_c-1) + azm_bin_c

   positiveA:copy(a[1]) 
   positiveB:copy(b[1])
   negativeC:copy(c[1])
  
   local example = {{positiveA, torch.Tensor(1):fill(pose_bin_a)},
                    {positiveB, torch.Tensor(1):fill(pose_bin_b)},
                    {negativeC, torch.Tensor(1):fill(pose_bin_c)}}
  
  return example
end

end



function run_batch( cloned_nets, dataset, batch_size, criterion, run_backward_step)

   local acc_loss, mistakes = 0 , 0
   
   for iteration=1,batch_size do
	
      inputs = sample_example(dataset)
      
      local outputs = {}

      for i=1,3 do
        outputs[i] = cloned_nets[i]:forward(inputs[i])
      end
    
      local loss = criterion:forward( outputs)
      acc_loss = acc_loss + loss

      if ( loss > 0 ) then

	 mistakes = mistakes + 1

	 if ( run_backward_step ) then
	    
	    gradients = criterion:backward(outputs)
		
	
            for i=1,3 do
	--	print(i, gradients[i]:norm())	
	         cloned_nets[i]:zeroGradParameters()
	         cloned_nets[i]:backward(inputs[i],gradients[i])
	    	 cloned_nets[i]:updateParameters(learningRate)
	    end
	 end           
      end
   end	
 
   return acc_loss, mistakes/batch_size
end


function train_nets( cloned_nets, train_dataset, valid_dataset)
   
   print( "Training is about to start..." )
   
  
-- local criterion =  nn.L1HingeEmbeddingCriterion(1)  
 local criterion =  nn.DistanceCriterion(1)
--   local criterion =  nn.CosineMarginCriterion(1)
   
   local crit_loss_train,  crit_loss_valid, error_train, error_valid
   
   -- train the network manually using stochastic gradient descent
   print ("epoch", "crit_loss_train", "crit_loss_valid", "error_train", "error_valid")
   
   local min_error_valid = 1.0
   
   for epoch=1,nb_epochs do
      
      crit_loss_train, error_train = run_batch( cloned_nets, train_dataset, examplesPerBatch, criterion, true)
     
      if ( epoch % valid_freq == 1) then
      
	 crit_loss_valid, error_valid = run_batch( cloned_nets, valid_dataset, examplesPerBatch, criterion, false)
	 
	 if (error_valid < min_error_valid) then
	    min_error_valid = error_valid
	    save_to_disk( cloned_nets[1], model_filepath )
	 end
      end
      
      print ("TRAIN", epoch, crit_loss_train, crit_loss_valid, error_train, error_valid)
      
   end    
   
end

function preprocess(dataset, mean, std)

    print("Pre-processing a dataset")
   
--[[	
    local img_64 = torch.Tensor(dataset[1][1][1]:size(1), dataset[1][1][1]:size(2), 1)			
  	
   

    for part_index=1,#dataset do
	for i=1,#dataset[part_index] do

	    local orig = dataset[part_index][i][1]
	    img_64:copy(orig):add(128)
	    edges = lab.max(imgprocessing.ant(img_64),3)
	    orig:copy(edges)

	end
  
    collectgarbage()
    end
--]]
    -- normalize
    dataset:shiftData(-mean)
    dataset:mulData(1/std)

end



function load_datasets()

   if load_training then  -- just because sometimes we don't want to load all the data
   	train_dataset = Dataset:load(files_prefix .. "train.dat")
   	train_dataset:printInfo()

	train_data_mean = train_dataset:getMean()
   	train_data_std  = train_dataset:getStd()	
        preprocess(train_dataset, train_data_mean, train_data_std)
   end

   print(" mean = " , train_data_mean, " std = ", train_data_std )
   
   if load_validation then

	valid_dataset = Dataset:load(files_prefix .. "valid.dat")
	valid_dataset:printInfo()
   	preprocess(valid_dataset, train_data_mean, train_data_std)

   end
   
   if load_testing then 

	test_dataset  = Dataset:load(files_prefix .. "test.dat" )
   	test_dataset:printInfo()
   	preprocess(test_dataset, train_data_mean, train_data_std)

   end

	
end


function main()
   
   log_output = false
   train_mode = false
   load_training, load_validation, load_testing = true, true, true

   nb_margin_bins   = 0
   K, M, nb_features  = 4, 4, 50     
  
   azm_bins, elv_bins = 9, 3 -- 18, 9
   azimuth_bins = DiscreteInterval:new(0,360, azm_bins,true)
   elevation_bins = DiscreteInterval:new(30,75, elv_bins, false)
   

   
   nb_epochs = 10000
   examplesPerBatch = 1000
   validationSize = 5000  
   learningRate = 0.1
   valid_freq = 20
 

  -- The first two arguments are mandatory filepaths, and then you can set parameters their name 
  -- E.g:
  -- > qlua learn_pose_indexed_space.lua ~/data/full-data- ~/experiments/model.ann M=10 train_mode=true
  -- global variables M and train_mode will have their default values overwritten by the values you passed
   
   files_prefix = arg[1] 
   model_filepath = arg[2]

  for i=3,#arg do

    local make_parameter_assignment = loadstring(arg[i])
    make_parameter_assignment()

   end

   if (log_output) then 
   -- no buffering for stdout so that I can run: 
   -- > lua my_script.lua | tee logfile.txt	
   io.stdout:setvbuf "no"
   -- redefining print function to print date/time
   do
      local oldprint = print   
      function print(...)      
	 oldprint(os.date("%x %X"), ...) 
      end
   end
   end

   print_global_variables()		
  load_datasets(train_mode) 
   
   if (train_mode) then 
     
      full_net, feature_extractors, pose_corrector = create_full_network()
      cloned_nets = {full_net, full_net:clone('bias','weight'),  full_net:clone('bias','weight') }
      train_nets( cloned_nets, train_dataset, valid_dataset)
   else
      
      	full_net = load_from_disk(model_filepath)
    	feature_extractors = full_net:get(1):get(1)
	pose_corrector = full_net:get(2)  
   end
      
   -- test_all_parts(test_dataset)
   
end



main()



