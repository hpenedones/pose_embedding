
require 'gfx'
require 'torch'
require 'random'

dofile('utilities.lua')

basepath=arg[1]
filepath=arg[2]
output_prefix=arg[3]



function main()

	file = io.open(filepath,"r")

	learning_dataset, test_dataset = {} , {}
	
	for i=1,15 do
		table.insert(learning_dataset, {})
		table.insert(test_dataset, {})
	end


	win = gfx.Window(100,100)

	for line in file:lines() do
		tokens = split(line, " ")
		local image_filepath = tokens[1]
		local face_id = tokens[2] + 0
		local angle_id = tokens[3] + 1
		
		
		print(face_id, angle_id)
		
		image = gfx.loadPNG( basepath .. image_filepath,1)
		image:resize(29,29,1)
		win:blit(image)
		
		if ( face_id > 10 and angle_id > 10 ) then
			table.insert(test_dataset[face_id], {image, angle_id})
		else
			table.insert(learning_dataset[face_id], {image, angle_id})
		end
		
	end

	file:close() 
	
	train_dataset, valid_dataset = split_dataset(learning_dataset, 0.7)
	
	save_to_disk(train_dataset, output_prefix .. "train.dat")
	save_to_disk(valid_dataset, output_prefix .. "valid.dat")
	save_to_disk(test_dataset,  output_prefix .. "test.dat")
	
end


main()	
