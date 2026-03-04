require 'torch'
require 'gfx'
require 'random'

dofile('draw_letter.lua')
dofile('utilities.lua')
dofile('dataset.lua')

local characters = { "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
		 "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z" }

local angle_offsets = {}


function create_dataset(samples_per_angle, apply_perturbations)

	
	local dataset = Dataset:new()
	for c=1,#characters do
		table.insert(dataset, {})
	end
	
	for c=1,#characters do
				
          for i=0, nb_angular_bins-1 do
			
	    local angle_shift = 360/nb_angular_bins
	    local angle = (angle_offsets[c] + i*angle_shift ) % 360

	    for k=1,samples_per_angle do
					
		local image_ptr =  drawLetter(characters[c], image_size, angle, apply_perturbations )
		local image = torch.Tensor(image_size, image_size,1):copy(image_ptr)
		
		table.insert(dataset[c], {image, angle})
	
	    end
	  end	

	end
	
	dataset["part_names"] = characters
	
	return dataset
end



function init_angle_offsets(use_random_offsets)

	for i=1,#characters do
	
		local angle_offset = 0
		if ( use_random_offsets ) then
			angle_offset = random.random() % 360
		end
		
		table.insert(angle_offsets, angle_offset)
	
	end

end


function main()

	
        nb_train_chars = 18
        nb_valid_chars = 2
        nb_angular_bins = 360
        image_size = 96
	nb_samples_per_view = 1

	local apply_perturbations = false
	local use_random_offsets  = false

        local output_prefix = arg[1]
	
	init_angle_offsets(use_random_offsets)
		
	local full_dataset = create_dataset(nb_samples_per_view, apply_perturbations)
	
	local train_dataset = full_dataset:narrowByParts(1, nb_train_chars)
	local valid_dataset = full_dataset:narrowByParts(nb_train_chars + 1, nb_train_chars + nb_valid_chars)
	local test_dataset = full_dataset:narrowByParts(nb_train_chars + nb_valid_chars + 1, #characters)
		
	save_to_disk(train_dataset, output_prefix .. "train.dat")
	save_to_disk(valid_dataset, output_prefix .. "valid.dat")
	save_to_disk(test_dataset,  output_prefix .. "test.dat")
	
end


main()
