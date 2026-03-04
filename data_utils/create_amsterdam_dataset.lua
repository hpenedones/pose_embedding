require 'gfx'
require 'torch'
require 'random'
require 'image'

dofile('utilities.lua')
dofile('dataset.lua')


data_basepath=arg[1]
index_filename=arg[2]
output_prefix=arg[3]


function main()

   full_dataset = Dataset:new()
   
   local nb_objects = 1000
   local object_names = {}
   
   for i=1,nb_objects do
      if (i % 20 == 1) then
	 table.insert(object_names, "object_" .. i)	
	 table.insert(full_dataset, {})
      end
   end
   
   full_dataset["part_names"] = object_names

   index_file = io.open(data_basepath .. index_filename,"r")
   
   -- w = gfx.Window()
   
   local sample_counter = 0
   local object_counter = 0
   
   for line in index_file:lines() do
      
      tokens = split(line, " ")
      local image_filepath = tokens[1]
      local object_id = tokens[2] + 0
      local azimuth	= tokens[3] + 0
      
      if (object_id % 20 == 1) then
	 
	 object_counter = math.floor(object_id / 20) + 1 
	 sample_counter = sample_counter + 1 
	 print(sample_counter) -- , object_id, azimuth)
	 
	 img_orig = gfx.loadPNG( data_basepath .. image_filepath,1)
	 
	 --	w:blit(img_orig)
	 --	img_orig:resize(96,72,1)
	 img_orig:resize(96,96,1)
	 
	 table.insert(full_dataset[object_counter], {img_orig, azimuth})
      end			
   end

   index_file:close() 
   
   train_dataset = full_dataset:narrowByParts(1,35)
   valid_dataset = full_dataset:narrowByParts(36, 40)
   test_dataset = full_dataset:narrowByParts(41, 50)
   
   save_to_disk(train_dataset, output_prefix .. "train.dat")
   save_to_disk(valid_dataset, output_prefix .. "valid.dat")
   save_to_disk(test_dataset,  output_prefix .. "test.dat")
   
end


main()	
