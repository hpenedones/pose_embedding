
require 'gfx'
require 'torch'
require 'random'
require 'image'

dofile('../includes/utilities.lua')
dofile('../includes/dataset.lua')


data_basepath=arg[1]
index_filename=arg[2]
output_prefix=arg[3]
ntrain = arg[4] + 0
nvalid = arg[5] + 0
ntest = arg[6] + 0


-- sets tranparents pixels to white
function pixel_blend(pixel, alpha) 
   if alpha==0 then 
     return 1 
   else return pixel*alpha 
   end 
end

function main()

	local max_objects= ntrain + nvalid + ntest

	full_dataset = Dataset:new()
	full_dataset.part_names	= {}
	
	
	index_file = io.open(index_filename,"r")
	

	for subfolder in index_file:lines() do


	    print(subfolder)
	    table.insert(full_dataset.part_names, subfolder)
	    table.insert(full_dataset, {})	

	    for elevation = 30,70,5 do   -- using the same elevations as NORB
		for azimuth = 0,340,20 do
		 
		   local image_filepath = string.format("az_%03d_el_%03d.png",azimuth, elevation)   
		   local img_gray = gfx.loadPNG( data_basepath .. "/" .. subfolder .. "/" .. image_filepath,1)
		   local img_orig = gfx.loadPNG( data_basepath .. "/" .. subfolder .. "/" .. image_filepath,4)
		   local img_alpha_channel = img_orig:narrow(3,4,1)
		   -- has size 240x240
		    
		   img_gray:map(img_alpha_channel, pixel_blend) 
		    
		    local downscale_img = torch.Tensor(96,96)
		    image.scale(img_gray, downscale_img)
		    downscale_img:resize(96,96,1)
		
--		    local char_t = torch.CharTensor(96,96,1):copy( downscale_img:mul(255):add(-128))		
		    table.insert(full_dataset[#full_dataset], {downscale_img, azimuth, elevation})
	
		end
	    end

	    if #full_dataset >= max_objects then 
		break
	    end
	end

	index_file:close() 
	
	full_dataset:shuffleParts()
	
	if (ntrain > 0 ) then
	train_dataset = full_dataset:narrowByParts(1,ntrain)
	save_to_disk(train_dataset, output_prefix .. "train.dat")
	end
	if (nvalid > 0) then
	valid_dataset = full_dataset:narrowByParts(ntrain + 1, ntrain+nvalid)
	save_to_disk(valid_dataset, output_prefix .. "valid.dat")
	end
	if (ntest > 0) then 
	test_dataset  = full_dataset:narrowByParts(ntrain+nvalid+1, #full_dataset)
	save_to_disk(test_dataset,  output_prefix .. "test.dat")
	end
end


main()	
