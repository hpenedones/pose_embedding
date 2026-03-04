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


-- here we set up the architecture of the neural network
function create_feature_extractors()

   local g_function = nn.Sequential()                           -- input   80x80x1        
   ------------------------------------------------------------------------------------------------                                            
   g_function:add(nn.SpatialConvolution(1,K,6,6,2,2))           -- becomes 38x38xK (a pixel will be lost)
--   g_function:add(nn.SpatialMax(K,2,2,2,2))                   -- becomes 
   g_function:add(nn.HardTanh())
   g_function:add(nn.SpatialConvolution(K,M,6,6,2,2))           -- becomes 17x17xM
--   g_function:add(nn.SpatialMax(M,2,2,2,2))         		-- becomes 
   g_function:add(nn.HardTanh())
--   g_function:add(nn.Reshape(17*17*M))                          -- becomes 
--   g_function:add(nn.Linear(17*17*M, nb_features))              -- becomes
--   g_function:add(nn.Reshape(1,1,nb_features))                      -- becomes 
    g_function:add(nn.SpatialConvolution(M, nb_features,17,17,1,1))   


   return g_function
end

function create_full_network()

  local parallel_table = nn.ParallelTable()
  
  local feature_extractors =  create_feature_extractors(nb_features, K, M) 
  local nLookup = azimuth_bins.nb_bins*elevation_bins.nb_bins
--  local pose_corrector = nn.LookupLinear( nLookup, nb_features, nb_features)
--  local pose_corrector = nn.ModuloShift(azimuth_bins.nb_bins)
  local pose_corrector = nn.LookupSpatialConvolution( nLookup, nb_features, nb_features, 1, 1, 1, 1)  


  parallel_table:add( feature_extractors )
  parallel_table:add( nn.Identity() )
  
  local full_net = nn.Sequential()
  full_net:add(parallel_table)
  full_net:add(pose_corrector)
  full_net:add(nn.Reshape(nb_features))  -- only makes sense during training when using a LookupSpatialConvolution 
  return full_net, feature_extractors, pose_corrector

end



function rnd(lim)
	return random.random()%(2*lim+1) - lim
end


function sample_example(dataset)

   local part_index = dataset:getRandomPartIndex()
   local a = dataset:sampleFromPart(part_index)
   local b = dataset:sampleFromPart(part_index)
   local c = dataset:sampleFromPart(part_index)
   
   local azm_bin_a = 1 -- + random.random() % azimuth_bins.nb_bins  -- apply a random offset in azimuth  
   local azm_bin_b = 1 + (azm_bin_a + azimuth_bins:get_bin_diff_from_reals(a[2], b[2])) % azimuth_bins.nb_bins
   local azm_bin_c = 1 + (azm_bin_a + azimuth_bins:get_bin_diff_from_reals(a[2], c[2])) % azimuth_bins.nb_bins 

   azm_bin_c = azimuth_bins:get_different_bin(azm_bin_c)
   
   local elv_bin_a, elv_bin_b, elv_bin_c = 1, 1, 1
   if ( a[3] ) then
       elv_bin_a = elevation_bins:get_bin(a[3]) 
       elv_bin_b = elevation_bins:get_bin(b[3])
       elv_bin_c = elevation_bins:get_bin(c[3])
       elv_bin_c = elevation_bins:get_different_bin(elv_bin_c)
   end
   -- generate a random wrong pose

   local pose_bin_a =  azimuth_bins.nb_bins*(elv_bin_a-1) + azm_bin_a
   local pose_bin_b =  azimuth_bins.nb_bins*(elv_bin_b-1) + azm_bin_b
   local pose_bin_c =  azimuth_bins.nb_bins*(elv_bin_c-1) + azm_bin_c

   -- also introduce wrong pose in location (equivalent to shifting image)
   local dx, dy = rnd(border), rnd(border);

   local positiveA = a[1]:sub(border+1, border+img_size, border+1, border+img_size)
   local positiveB = b[1]:sub(border+1, border+img_size, border+1, border+img_size)
   local negativeC = c[1]:sub(border+1+dx, border+img_size+dx, border+1+dy, border+img_size+dy)


   local example = {{positiveA, torch.Tensor(1):fill(pose_bin_a)},
                    {positiveB, torch.Tensor(1):fill(pose_bin_b)},
                    {negativeC, torch.Tensor(1):fill(pose_bin_c)}}
  
  return example
end

function sample_n_examples(dataset, nb_examples)
    
  examples_table = {}
  for i=1,nb_examples do
      examples_table[i] = sample_example(dataset)
  end

return examples_table
end


function run_batch( cloned_nets, examples_table, criterion, run_backward_step)

   local acc_loss, mistakes = 0 , 0
   
   for iteration, inputs in ipairs(examples_table) do
      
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
	         cloned_nets[i]:zeroGradParameters()
	         cloned_nets[i]:backward(inputs[i],gradients[i])
	    	 cloned_nets[i]:updateParameters(learningRate)
	    end
	 end           
      end
   end	
 
   return acc_loss, mistakes/#examples_table
end


function train_nets( cloned_nets, train_dataset, valid_dataset)
   
   print( "Training is about to start..." )
   
  
-- local criterion =  nn.L1HingeEmbeddingCriterion(1)  
   local criterion =  nn.DistanceCriterion(1)
   
   local crit_loss_train,  crit_loss_valid, error_train, error_valid
   
   -- train the network manually using stochastic gradient descent
   print ("epoch", "crit_loss_train", "crit_loss_valid", "error_train", "error_valid")
   
   -- will always use the same validation set (to avoid sampling effect estimating error)
   local validation_examples = sample_n_examples(valid_dataset, validationSize)
   local min_error_valid = 1.0
   
   for epoch=1,nb_epochs do
      
      local training_examples = sample_n_examples(train_dataset, examplesPerBatch)
      crit_loss_train, error_train = run_batch( cloned_nets, training_examples, criterion, true)
     
      if ( epoch % valid_freq == 1) then
      
	 crit_loss_valid, error_valid = run_batch( cloned_nets, validation_examples, criterion, false)
	 
	 if (error_valid < min_error_valid) then
	    min_error_valid = error_valid
	    save_to_disk( cloned_nets[1], model_filepath )
	 end
      end
      
      print ("TRAIN", epoch, crit_loss_train, crit_loss_valid, error_train, error_valid)
      
   end    
   
end


function max2d(matrix)

    local max_per_row, indices_max = lab.max(matrix,2)	
    
    local gbl_max, indA = lab.max(max_per_row)
    local indB = indices_max[indA[1][1]]

    return indA[1][1], indB[1], gbl_max[1][1]

end




function get_all_pairs_distances( A , B, distances)

    distances = distances or torch.Tensor(A:size(1), B:size(1))

    for i=1,A:size(1) do
	for j=1,B:size(1) do
	    distances[i][j] = A[i]:dot(B[j])
	end
    end

    return distances
end


function pose2index(pose_tensor)

	local elv_bin = pose_tensor[1]
	local azm_bin = pose_tensor[2]
   	local pose_index =  azimuth_bins.nb_bins*(elv_bin-1) + azm_bin

	return pose_index
end



function correct_for_pose(pose_corrector, pose_space, features)
	
    local pose_index = torch.Tensor(1):fill(1)
    pose_corrector:forward({features, pose_index})
    local dims = pose_corrector.output:size()
    assert(dims:size(1) == 3) 
    local pose_corrected_features = torch.Tensor( dims[1], dims[2], pose_space:size(1), dims[3])

    for i=1,pose_space:size(1) do
	pose_index[1] = pose2index(pose_space[i]) 
	pose_corrected_features:select(3,i):copy(pose_corrector:forward({features, pose_index}))
    end

    return pose_corrected_features

end


-- todo: make this more general and less hardcoded
function estimate_poses(pose_corrector, pose_spaceA, pose_spaceB, featA, featB)

print(featA:size()); print(featB:size())

    local corrected_featA = correct_for_pose(pose_corrector, pose_spaceA, featA)
    local corrected_featB = correct_for_pose(pose_corrector, pose_spaceB, featB)

    -- todo: make this more general and less hardcoded
    assert(corrected_featA:size(1)==1 and corrected_featA:size(1)==1)	
    
    local w = corrected_featB:size(1)
    local h = corrected_featB:size(2)
    local pA = corrected_featA:size(3)
    local pB = corrected_featB:size(3)

    responses = torch.Tensor(w, h, pA, pB)   
    local results = torch.Tensor(w*h, 7)
    local row = 0
    for i=1,w do 
	    for j=1,h do
	     row = row + 1
	     get_all_pairs_distances(corrected_featA[1][1], corrected_featB[i][j], responses[i][j])
	
	     local indA, indB, response = max2d(responses[i][j])

	     results[row][1] = i
	     results[row][2] = j
	     results[row][3] = pose_spaceA[indA][1]
	     results[row][4] = pose_spaceA[indA][2]
	     results[row][5] = pose_spaceB[indB][1]
	     results[row][6] = pose_spaceB[indB][2]
	     results[row][7] = response
	   
	   --  print(i, j, pose_spaceA[indA][1], pose_spaceA[indA][2], pose_spaceB[indB][1], pose_spaceB[indB][2], response)


	    end
    end

    local max_response, index = lab.max(results:select(2,7))
    
    return results[index[1]]
end

function extract_features(feature_extractors, dataset, part_index)


    feature_extractors:forward(dataset[part_index][1][1])

    local dims = feature_extractors.output:size()
    local nsamples = #dataset[part_index] 

    local features = torch.Tensor(nsamples, dims[1], dims[2], dims[3]) -- hardcoded
    
    for i=1,#dataset[part_index] do
	features[i]:copy(feature_extractors:forward(dataset[part_index][i][1]))
    end

    return features
end


function get_mod_diff( bin_1 , bin_2, nb_bins)

   local diff = bin_2 - bin_1
   
	if ( diff > nb_bins/2) then
     	 diff = diff - nb_bins
   	end
  	if ( diff <= -nb_bins/2) then
      	 diff = diff + nb_bins
   	end
   return diff
end

--[[ Visualization code
  print(#errors_table)
  if (w_hist == nil or tostring(w_hist.lcairo_object.listener) == "qt.zombie") then 
   w_hist =  gfx.Window(400,400,dataset["part_names"][part_index]) -- ImageSurface()
  end
   w_hist:cls()
   w_hist:hist(l1_errors, nb_pose_bins):axis( -nb_pose_bins/2, nb_pose_bins/2+1)
   
   if (out_folder ~= nil ) then
      w_hist:writePNG( out_folder .. '/hist_' .. dataset["part_names"][part_index] .. '.png')
   end
--]]

--    local elvB = elevation_bins:get_bin(sampleB[3])
--    local azm_diff = azimuth_bins:get_bin_diff_from_reals(sampleA[2], sampleB[2])
--    local indA, indB, val = estimate_poses(pose_corrector, pose_spaceA, pose_spaceB, featA, featB)
--    return { truth={elvB, 1+azm_diff}, pred=pose_spaceB[indB]}


function test_pair( sampleA, sampleB, featA, featB)
    
    if featA == nil then
       feature_extractors:forward(sampleA)
       featA = torch.Tensor():resizeAs(feature_extractors.output):copy(feature_extractors.output)
    end
    if featB == nil then
       feature_extractors:forward(sampleB)
       featB = torch.Tensor():resizeAs(feature_extractors.output):copy(feature_extractors.output)
    end

    return estimate_poses(pose_corrector, pose_spaceA, pose_spaceB, featA, featB)

     
end


function test_part( dataset, part_index, sparsity_factor)

  sparsity_factor = sparsity_factor or 1
  assert(sparsity_factor <= 1)

  local features = extract_features( feature_extractors, dataset, part_index)
  local samples = dataset[part_index]

  local predictions = {}	

  local tested_pairs = 0
  for i=1,#samples do
      for j=1,#samples do
	 if ( random.uniform(0,1) < sparsity_factor) then

		-- ground truth 	
		local elvB = elevation_bins:get_bin(samples[i][3])
	        local azm_diff = azimuth_bins:get_bin_diff_from_reals(samples[i][2], samples[j][2])
	
		-- prediction	
		
		local sub_features = features[i]:narrow(1,3,1):narrow(2,3,1) -- hardcoded!!!
		local estimate = estimate_poses(pose_corrector, pose_spaceA, pose_spaceB, sub_features, features[j])
		 		 
		table.insert(predictions, { truth={elvB, 1+azm_diff}, pred={estimate[5], estimate[6]} } )

	
		tested_pairs = tested_pairs + 1
	end
      end
      
   end
   
   print("tested ", tested_pairs, " pairs")

   return  predictions
end



function test_all_parts(dataset, fraction, out_folder) 
   
   fraction = fraction or 1.0           -- default value if function called without second argument
   local total_nb_mistakes = 0
   local total_nb_samples = 0
  
   local results = {} 

   for c=1,#dataset do
      
      local part_mistakes, part_error = 0, 0
      local l1_errors
      
      assert(#dataset[c] > 0)
      
      part_mistakes, part_error, l1_errors = test_part(dataset, c, fraction, out_folder) 
      total_nb_samples = total_nb_samples + l1_errors:size()[1]
      total_nb_mistakes= total_nb_mistakes + part_mistakes
      
      print( dataset["part_names"][c] .. " error= " .. part_error)

      table.insert(results, { test_error = part_error, object_id = dataset["part_names"][c] })
  end    

   local avg_error = total_nb_mistakes / total_nb_samples
   
   print ( "average error = " , avg_error)
   
   return results
end


function generate2dHistogram(results)

    local hist=torch.Tensor(18,9):fill(0) -- hardcoded!	

	for i=1,#results do
		
	    	local col = get_mod_diff(results[i].truth[1], results[i].pred[1], elevation_bins.nb_bins)
		local row = get_mod_diff(results[i].truth[2], results[i].pred[2], azimuth_bins.nb_bins)

		hist[row+9][col+5] = hist[row+9][col+5] + 1
	end
return hist 
end

-- FIX:  lots of hardcoded stuff!
function plot2dHistogram(hist, dataset, part_index, pixel_size, out_folder, intensity_shift)

    pixel_size = pixel_size or 20
    intensity_shift = intensity_shift or 0	


    local w= gfx.ImageSurface(hist:size(1)*pixel_size + 96,hist:size(2)*pixel_size, dataset.part_names[part_index])
    w:blit(hist / hist:max(), pixel_size, 97, 1)
    w:blit(dataset[part_index][1][1] + intensity_shift)

    w:writePNG(out_folder ..  dataset.part_names[part_index] .. ".png" )

end

function preprocess(dataset, mean, std)

    print("Pre-processing a dataset")
    local edges = torch.Tensor(dataset[1][1][1]:size(1), dataset[1][1][1]:size(2), 1)	

    for part_index=1,#dataset do
	for i=1,#dataset[part_index] do

	    local orig = dataset[part_index][i][1]
	    edges = lab.max(imgprocessing.ant(orig:mul(255)),3)
	    orig:copy(edges)

	end
  
    collectgarbage()
    end

    -- normalize
    -- dataset:shiftData(-mean)
    -- dataset:mulData(1/std)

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


   border=8;
   img_size=80;

   nb_margin_bins   = 0
   K, M, nb_features  = 1, 1, 50     
  
   azm_bins, elv_bins = 18, 9
   azimuth_bins = DiscreteInterval:new(0,360, azm_bins,true)
   elevation_bins = DiscreteInterval:new(30,75, elv_bins, false)
   
   pose_space = torch.Tensor(elv_bins*azm_bins,2)
   pose_spaceA = torch.Tensor(elv_bins, 2)
   pose_spaceB = pose_space


   for azm=1,azm_bins do
       for elv=1,elv_bins do
	   local index = (elv-1)*azm_bins + azm
 	   pose_space[index][1], pose_space[index][2] = elv, azm
 	   pose_spaceA[elv][1], pose_spaceA[elv][2] = elv, 1
       end
   end


   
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



