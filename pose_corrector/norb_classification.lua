require 'torch'
require 'nn'
require 'gfx'
require 'imglayers'
require 'imgprocessing'

dofile('../includes/training_hacks.lua')  -- clever tricks to speed up gradient descent
dofile('../includes/utilities.lua')
dofile('../includes/dataset.lua')

dofile('DiscreteInterval.lua')
dofile('LookupLinear.lua')


function format_sample(sample)
	
  local azm_bin  = azimuth_bins:get_bin(sample[2])
  local elv_bin  = elevation_bins:get_bin(sample[3])
  local pose_bin = azimuth_bins.nb_bins*(elv_bin-1) + azm_bin
  local pose_bin_t = torch.Tensor(1):fill(pose_bin)
  local img = sample[1]:sub(border+1, border+img_size, border+1, border+img_size)

  return {data={img, pose_bin_t}, label=-1}	

end

function sample_n_examples(dataset, nb_examples)
    
 local examples_table = {}
  for i=1,nb_examples do
      local part_index = dataset:getRandomPartIndex()
      local sample =  dataset:sampleFromPart(part_index)
      examples_table[i] = format_sample(sample)
      examples_table[i].label= part_index
  end

return examples_table
end

function compute_embeddings(network, samples)

	assert(#samples >= 1)

	network:forward(samples[1].data)  -- forward one sample to check the size of the output of network
	local dims = network.output:size()
	local out_dims = torch.LongStorage(dims:size(1)+1)
	out_dims[1] = #samples
	for i=1,dims:size(1) do out_dims[i+1] = dims[i] end

	print(out_dims)

	local embeddings = torch.Tensor(out_dims)
	embeddings[1]:copy(network.output)
	
	for i=2,#samples do
		embeddings[i]:copy(network:forward(samples[i].data))
	end

	return embeddings

end


function nearest_neighbours_predictions(train_samples, test_samples)

	local train_embedds = compute_embeddings(full_net, train_samples)
	local test_embedds = compute_embeddings(full_net, test_samples)

	local dists = train_embedds * test_embedds:t()

	local max_responses, indices = lab.max(dists)

	return max_responses:resize(max_responses:size(2)), indices:resize(indices:size(2)) 
end


function estimate_classification_error(ntrain, ntest)

	local train_samples=sample_n_examples(train_dataset, ntrain)
	local test_samples=sample_n_examples(train_dataset, ntest)

	local max_responses, indices = nearest_neighbours_predictions(train_samples, train_samples)

	local mistakes = 0
	for i=1,indices:size(1) do
		local prediction = train_samples[indices[i]].label
 		local truth      = test_samples[i].label 
		print ( prediction, truth )

		if (prediction ~= truth) then
			mistakes = mistakes + 1
		end
	end

	local err = mistakes / indices:size(1)

	print(err)

	return err
end




function preprocess(dataset, mean, std)

    print("Pre-processing a dataset")

    for part_index=1,#dataset do
	for i=1,#dataset[part_index] do

	    local orig = dataset[part_index][i][1]
	    local edges = lab.max(imgprocessing.ant(orig:mul(255)),3)
	    orig:copy(edges)

	end
  
    collectgarbage()
    end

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
   load_training, load_validation, load_testing = true, true, true
   
   border=8;
   img_size=80;
   azm_bins, elv_bins = 18, 9
   azimuth_bins = DiscreteInterval:new(0,360, azm_bins,true)
   elevation_bins = DiscreteInterval:new(30,75, elv_bins, false)
  

  -- The first two arguments are mandatory filepaths, and then you can set parameters by their name, E.g:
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
   load_datasets() 
   full_net = load_from_disk(model_filepath)
   
end



main()

