require 'torch'
require 'nn'
require 'gfx'
require 'imglayers'
require 'imgprocessing'

dofile('../includes/training_hacks.lua')  -- clever tricks to speed up gradient descent
dofile('../includes/utilities.lua')
dofile('../includes/dataset.lua')
dofile('../includes/lush_io.lua')

dofile('DiscreteInterval.lua')
dofile('ModuloShift.lua')
dofile('LookupLinear.lua')
dofile('LookupSpatialConvolution.lua')

-- test (ronan)

-- here we set up the architecture of the neural network
function create_network()

   local net = nn.Sequential()                           -- input   96x96x1        
   ------------------------------------------------------------------------------------------------                                            
   net:add(nn.SpatialConvolution(1,K,6,6,2,2))           -- becomes 46x46xK (a pixel will be lost)
   net:add(nn.HardTanh())
   net:add(nn.SpatialConvolution(K,M,6,6,2,2))           -- becomes 21x21xM
   net:add(nn.HardTanh())
   net:add(nn.Reshape(21*21*M))   
   net:add(nn.Linear(21*21*M, nb_classes))   
   net:add(nn.LogSoftMax()) 

   return net
end

do

local input = torch.Tensor(96,96,1)

function run_batch( net, dataset, batch_size, criterion, run_backward_step)

   local acc_loss, mistakes = 0 , 0
   
   for iteration=1,batch_size do

	-- sample example at random
	local index = 1 + random.random() % dataset.data:size(1)
	input:copy(dataset.data[index][1]):div(255)		
	local label = dataset.labels[index] + 1 
		
	local responses_per_class  =  network:forward(input) 
	local loss = criterion:forward( responses_per_class, label)
        acc_loss = acc_loss + loss

	network:zeroGradParameters()
	network:backward(input, criterion:backward(network.output, label))
	network:updateParameters(learningRate)

	local max_response, prediction = lab.max(responses_per_class) 

	if prediction[1] ~= label then
		mistakes = mistakes + 1
	end

   end	
   
  return acc_loss, mistakes/batch_size
end

end

function train_network( network, train_dataset, valid_dataset)
   
   print( "Training is about to start..." )
   
   local criterion = nn.ClassNLLCriterion()
   local crit_loss_train,  crit_loss_valid, error_train, error_valid
   
   -- train the network manually using stochastic gradient descent
   print ("epoch", "crit_loss_train", "crit_loss_valid", "error_train", "error_valid")
   
   local min_error_valid = 1.0
   
   for epoch=1,nb_epochs do
      
      crit_loss_train, error_train = run_batch( network, train_dataset, examplesPerBatch, criterion, true)
     
      if ( epoch % valid_freq == 1) then
      
	 crit_loss_valid, error_valid = run_batch( network, valid_dataset, examplesPerBatch, criterion, false)
	 
	 if (error_valid < min_error_valid) then
	    min_error_valid = error_valid
	    save_to_disk( network, model_filepath )
	 end
      end
      
      print ("TRAIN", epoch, crit_loss_train, crit_loss_valid, error_train, error_valid)
      
   end    
   
end

do 

local input = torch.Tensor(96,96,1)

function test_network(network, dataset)

   print("Testing network")
   local mistakes = 0 
   
   for index=1,dataset.data:size(1) do

	input:copy(dataset.data[index][1]):div(255)		
	local label = dataset.labels[index] + 1 
		
	local responses_per_class  =  network:forward(input) 
	local max_response, prediction = lab.max(responses_per_class) 

	if prediction[1] ~= label then
		mistakes = mistakes + 1
	end

   end	
   
  print("test error= ", mistakes/dataset.data:size(1))

end

end

function load_datasets()

  print("Loading datasets")
  local dataset = {}	
  dataset.data   = read_lush_tensor(files_prefix .. "dat.mat")
  dataset.labels = read_lush_tensor(files_prefix .. "cat.mat")
  
  if train_mode then  
 	train_dataset = dataset
	valid_dataset = train_dataset -- temporary hack
  else
 	test_dataset = dataset
  end

end


function main()
   
   log_output = false
   train_mode = false

   nb_epochs = 10000
   examplesPerBatch = 1000
   validationSize = 5000  
   learningRate = 0.1
   valid_freq = 20
   nb_classes = 5

   K, M = 4, 4 

  -- The first two arguments are mandatory filepaths, and then you can set parameters their name. E.g:
  -- > qlua baseline.lua ~/data/full-data- ~/experiments/model.ann M=10 train_mode=true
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
      train_network( network, train_dataset, valid_dataset)
   else
      network = load_from_disk(model_filepath)
      test_network(network, test_dataset)
   end
      
end



main()




