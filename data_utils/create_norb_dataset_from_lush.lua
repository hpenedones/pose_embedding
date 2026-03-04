require 'torch'

dofile('../includes/lush_io.lua')
dofile('../includes/utilities.lua')
dofile('../includes/dataset.lua')

data_prefix='/idiap/user/hpenedo/datasets/norb-small/originals/smallnorb-5x01235x9x18x6x2x96x96-testing-'
outfile='/idiap/user/hpenedo/datasets/norb-small/torch-dataset-test.dat' 

--data_prefix='/idiap/user/hpenedo/datasets/norb-small/originals/smallnorb-5x46789x9x18x6x2x96x96-training-'
--outfile='/idiap/user/hpenedo/datasets/norb-small/torch-dataset-train.dat' 


function load_norb(filepath_prefix)

	norb = {}
	norb.images = read_lush_tensor(filepath_prefix .. 'dat.mat')
	norb.info = read_lush_tensor(filepath_prefix .. 'info.mat')
	norb.categories = read_lush_tensor(filepath_prefix .. 'cat.mat')


	function norb:size() 
		return norb.categories:size(1)
	end


	function norb:getimage(index, camera)
		return norb.images:select(4,index):select(3,camera)
	end

	function norb:getazimuth(index)
		return norb.info:select(2,index)[3] * 10
	end

	function norb:getelevation(index)
		return norb.info:select(2,index)[2] * 5 + 30
	end


	function norb:getinstance(index)
		return norb.info:select(2,index)[1] + 1 
	end

	function norb:getcategory(index)
		return norb.categories[index] + 1 
	end

	function norb:getlight(index)
		return norb.info:select(2,index)[4] + 1
	end

	function norb:getdata(index, camera)
	
		local data_holder = {}
		data_holder.data_bytes = norb:getimage(index, camera)
		data_holder.camera = camera 
		data_holder.category = norb:getcategory(index)
		data_holder.instance = norb:getinstance(index)
		data_holder.light = norb:getlight(index)
		data_holder.elevation = norb:getelevation(index)
		data_holder.azimuth = norb:getazimuth(index)
	
		
		return data_holder
	end
	

	return norb
end


function organize_dataset(norb)
	
	local dataset = Dataset:new()
	
	local category_names = {"animal", "human", "airplane", "truck", "car"}

	local object_indices = {}
	
	for i=1,norb:size() do 
		for camera=1,2 do

			local sample = norb:getdata(i, camera)
		
			local object_name = category_names[sample.category] .. sample.instance

			if object_indices[object_name] == nil then
				table.insert(dataset.part_names, object_name)
				table.insert(dataset, {})
				object_indices[object_name] = #dataset.part_names
			end
		
			local object_id = object_indices[object_name]

			table.insert(dataset[object_id], sample)
		end
	end

	return dataset
end



function main()
 

	norb = load_norb(data_prefix)
	
	dataset = organize_dataset(norb)

	dataset:saveTo(outfile)	





end


main()
