
require 'gfx'
require 'torch'
require 'random'
require 'image'

dofile('../includes/utilities.lua')
dofile('../includes/dataset.lua')


data_basepath=arg[1]
index_filename=arg[2]
output_prefix=arg[3]




function main()



	full_dataset = Dataset:new()
	
	local nb_classes = 5
	local nb_instances = 10
	local nb_objects = nb_classes * nb_instances
	
	local class_names = {"animal", "human", "airplane", "truck", "car"}
	
	local train_objects = { true, true, true, true, false, true, false, false, false, false} -- original NORB split

	local object_names = {}
	
	for c=1,#class_names do
		for i=0,nb_instances-1 do
			local object_name = class_names[c] .. "_" .. i
			table.insert(object_names, object_name)	
			table.insert(full_dataset, {})
		end
	end
	
	full_dataset["part_names"] = object_names

	index_file = io.open(data_basepath .. index_filename,"r")
	
	local counter = 0
	for line in index_file:lines() do
		tokens = split(line, " ")
		local image_filepath = tokens[1]
		local camera	= tokens[2] + 0
		local category  = tokens[3] + 0 
		local instance  = tokens[4] + 0		
		local elevation = tokens[5] + 0
		local azimuth	= tokens[6] + 0
		local lighting	= tokens[7] + 0
		 
		 
		local object_id = category * 10 + instance + 1
		
		counter = counter + 1 
		print(counter) -- , object_id, category, instance, azimuth)
		
		if ( train_objects[instance+1] and camera == 0 ) then
		
		    	local sub_folder =  "/" .. category .. "_" .. instance .. "/" 
			img_orig = gfx.loadPNG( data_basepath .. sub_folder .. image_filepath,1)
			img_orig:resize(96,96,1)
			
			table.insert(full_dataset[object_id], {img_orig, azimuth, elevation, category + 1})
		end
		if counter % 1000 == 1 then
			collectgarbage()
		end

	end

	index_file:close() 
	
	train_dataset = full_dataset
--	valid_dataset = full_dataset:selectParts({4, 14, 24, 34, 44})
--	test_dataset = full_dataset:selectParts({5, 15, 25, 35, 45})
		
	save_to_disk(train_dataset, output_prefix .. "train.dat")
--	save_to_disk(valid_dataset, output_prefix .. "valid.dat")
--	save_to_disk(test_dataset,  output_prefix .. "test.dat")
	
end


main()	
