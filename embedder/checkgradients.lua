require 'torch'
require 'nn'
require 'gfx'

dofile('../includes/training_hacks.lua')  -- clever tricks to speed up gradient descent
dofile('../includes/utilities.lua')
dofile('../includes/dataset.lua')
dofile('../includes/DiscreteInterval.lua')
--dofile('myL1HingeEmbeddingCriterion.lua')

function checkGradient(name, input, gradInput, fx, x, dh, criterion, mlp)
   local approxGradInput = torch.Tensor():resizeAs(gradInput)
   local totalInputSize = input:nElement()
   for k=1,totalInputSize do
      local saveInput_ = input:storage()[k+input:storageOffset()-1]
      input:storage()[k+input:storageOffset()-1] = input:storage()[k+input:storageOffset()-1] + dh
      fxdh = criterion:forward(mlp:forward(x), y)
      input:storage()[k+input:storageOffset()-1] = saveInput_
      approxGradInput:storage()[k] = (fxdh - fx)/dh
   end
   diff = (approxGradInput-gradInput):norm()
   print('[' .. name .. ']',  ' norm of difference = ' .. string.format('%12g', diff))
end

-- here we set up the architecture of the neural network
function create_network()

   local g_function = nn.Sequential()                           -- input   96x96x1        
   ------------------------------------------------------------------------------------------------                                            
   g_function:add(nn.Reshape(96*96))
--   g_function:add(nn.Linear(96*96, nb_features))

   g_function:add(nn.Linear(96*96, 50))
   g_function:add(nn.HardTanh())
   g_function:add(nn.Linear(50, nb_features))
		  
--    g_function:add(nn.SpatialConvolution(1,K,6,6,2,2))           -- becomes 46x46xK (a pixel will be lost)
--    g_function:add(nn.HardTanh())
--    g_function:add(nn.SpatialConvolution(K,M,6,6,2,2))           -- becomes 21x21xM
-- --   g_function:add(nn.HardTanh())
--    g_function:add(nn.Reshape(21*21*M))   
-- --   g_function:add(nn.Linear(21*21*M, 50))   
--    g_function:add(nn.HardTanh())
--    g_function:add(nn.Linear(21*21*M, nb_features))   

  local network = nn.ParallelTable()
  network:add(g_function)
  network:add(g_function:clone())--'bias', 'weight'))

   return network
end


function has_similar_pose(a, b)

	local abs_azim_diff = math.abs(a[2] - b[2])
	local azim_diff = math.min(abs_azim_diff, 360- abs_azim_diff)
	
	local abs_elv_diff = math.abs(a[3] - b[3])
	local elv_diff = math.min(abs_elv_diff, 360- abs_elv_diff)
	
	if( azim_diff <= 40 and elv_diff <= 10) then
		return true	
	end

	return false

end

function sample_example(dataset)

   local object_index = dataset:getRandomPartIndex()
   local a, b = dataset:sampleFromPart(object_index),  nil
   local label

   if (random.random() % 2 == 0) then -- will use pose penalty

	label = 1	
--	repeat 
		b =  dataset:sampleFromPart(object_index)
--	until has_similar_pose(a,b)

   else 			      -- will use object penalty 
	local other_object = DiscreteInterval.get_different_bin(nil, object_index, 0, #dataset)
       	b = dataset:sampleFromPart(other_object)
	
	label = -1  
   end
   
  local example = { inputs={a[1], b[1]}, label=label}
  
  return example
end

do

--local w = gfx.Window(300,200)

function run_batch( network, dataset, batch_size, criterion, run_backward_step)

   local acc_loss, mistakes = 0 , 0

   random.manualSeed(1111)
   for iteration=1,batch_size do

      example = sample_example(dataset)
     
    --  w:cls()
    --  w:blit(example.inputs[1]); w:blit(example.inputs[2], 1, 100, 1); w:text( "" .. example.label, 200, 100, 100 )
	

      local outputs = network:forward(example.inputs)    
      local loss = criterion:forward( outputs, example.label)
      acc_loss = acc_loss + loss

--      print(loss)

      if ( loss > 0 ) then

	 mistakes = mistakes + 1

	 if ( run_backward_step ) then
	    
	    local gradients = criterion:backward(outputs, example.label)
	    network:zeroGradParameters()
	    network:backward(example.inputs, gradients)
	    network:updateParameters(learningRate)
	 end           
      end
   end	
 
   return acc_loss/batch_size, mistakes/batch_size
end

end

function train_nets(network, train_dataset, valid_dataset)
   
   print( "Training is about to start..." )


   local criterion =  nn.L1HingeEmbeddingCriterion(2)--math.sqrt(nb_features))  
--   local criterion =  nn.CosineEmbeddingCriterion(0.25)  


   do
      local inputSize = {96,96}
      local x = lab.rand(unpack(inputSize))
      local y = lab.rand(unpack(inputSize))
      local l = 1
      local dh = 0.000001

      local input = {x,y}
      local output = network:forward(input)
      local fx = criterion:forward( output, l)
      
      local gradients = criterion:backward(output, l)
      network:zeroGradParameters()
      network:backward(input, gradients)

      checkGradient('gradInput', x, network:get(1).gradInput, fx, input, dh, criterion, network)
      checkGradient('gradInput', y, network:get(2).gradInput, fx, input, dh, criterion, network)
--      checkGradient('gradW', network:get(1):get(2).weight, network:get(1):get(2).gradWeight, fx, input, dh, criterion, network)
      checkGradient('gradB', network:get(1):get(2).bias, network:get(1):get(2).gradBias, fx, input, dh, criterion, network)
      checkGradient('gradW', network:get(1):get(4).weight, network:get(1):get(4).gradWeight, fx, input, dh, criterion, network)
      checkGradient('gradB', network:get(1):get(4).bias, network:get(1):get(4).gradBias, fx, input, dh, criterion, network)

--      checkGradient('gradW', network:get(2):get(2).weight, network:get(2):get(2).gradWeight, fx, input, dh, criterion, network)
      checkGradient('gradB', network:get(2):get(2).bias, network:get(2):get(2).gradBias, fx, input, dh, criterion, network)
      checkGradient('gradW', network:get(2):get(4).weight, network:get(2):get(4).gradWeight, fx, input, dh, criterion, network)
      checkGradient('gradB', network:get(2):get(4).bias, network:get(2):get(4).gradBias, fx, input, dh, criterion, network)
      
      os.exit(0)
   end
   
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

   K, M, nb_features  = 10, 50, 20
 
   nb_epochs = 10000
   examplesPerBatch = 320
   validationSize = 5000  
   learningRate = 0.001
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
     
      network = create_network()
      train_nets(network, train_dataset:selectParts({1,2,3,4}), valid_dataset)
   else
     network = load_from_disk(model_filepath)
   end
      
   -- test_all_parts(test_dataset)
   
end



main()



