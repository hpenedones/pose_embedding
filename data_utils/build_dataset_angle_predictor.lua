require 'qtwidget'
require 'qttorch'
require 'gfx'
dofile('includes/basic_tools.lua')
dofile('includes/load_data.lua')
dofile('includes/extract_patch.lua')

function main()
	local inputs = table.load(arg[1])
	local output = arg[2]
	local width = 29
	local n_pts_per_object = 10
	local n_views_per_pts = 60

	extractPointInit(10, 10, width)
	local dataset = {}
	for k, input in ipairs(inputs) do -- iterate over objects
		print('object', k)
		local data = loadData(input)
		local n_pts = data[1].pts:size(2)
		-- count number of valid views for each point
		local n_valid_views = torch.Tensor(n_pts):zero()
		for _, v in ipairs(data) do -- iterage over views
			for i = 1, n_pts do -- iterate over points
				if validPoint(v, i) then
					n_valid_views[i] = n_valid_views[i] + 1
				end
			end
		end
		-- select pts with at least n_views_per_pts
		local selected = {}
		for i = 1, n_pts do -- iterate over points
			if n_valid_views[i] >= n_views_per_pts then 
				table.insert(selected, i) 
			end
		end	
		print('n_points', n_pts)
		print('selected', #selected)
		-- sample n_pts_per_object
		local sampled, n_selected = {}, #selected
		for i = 1, math.min(n_pts_per_object, n_selected) do
			local s = table.remove(selected, 1 + random.random() % #selected)
			table.insert(sampled, s)
		end
		print('sampled', #sampled)
		-- extract windows, with the angle label
		local list = {}
		for _, v in ipairs(data) do -- iterage over views
			for k, i in ipairs(sampled) do -- iterates over points
				if validPoint(v, i) then
					local patch = extractPoint(v, i)
					local angle = v.cam.view[2]
					if not list[k] then list[k] = {} end
					table.insert(list[k], {torch.Tensor( patch:size() ):copy(patch), angle} )		
				end
			end	
		end
		-- add new points to the dataset
		for _, v in ipairs(list) do 
			table.insert(dataset, v)
		end
	end
	-- shuffle the data
	print('Shuffling')
	for _, v in ipairs(dataset) do
	 table.shuffle(v)
	end
	table.shuffle(dataset)
	print('Saving')
	-- write output
	local file = torch.DiskFile(output, 'w'):binary()
	file:writeObject(dataset)
end

main()
