require 'qtwidget'
require 'qttorch'
require 'gfx'
dofile('includes/basic_tools.lua')
dofile('includes/load_data.lua')
dofile('includes/extract_patch.lua')
--dofile('includes/count_ferns.lua')
dofile('includes/drawing.lua')

function main()
	local width = 48
	local	input = arg[1]
	local index = tonumber(arg[2])
	local output = arg[3]	
	extractPointInit(10, 10, width)

	local list = {}
	for i = 0, 255 do 
		local input_name = string.format("%s/output_%04d", input, i)	
		local data = loadDatum(input_name)
		local picture, angle = nil, data.cam.view[2]
		if validPoint(data, index) then 
			local patch = extractPoint(data, index)
			picture = torch.Tensor(width, width, 1)
			picture:copy(patch):div(255)
		end
		table.insert(list, {picture, angle})
		print(i)
	end

	table.sort(list, function(a,b) return a[2] < b[2] end)
	local full_picture = torch.Tensor(16*(width+1), 16*(width+1), 1):fill(0.5)
	for k, v in ipairs(list) do 
		local i = k - 1
		local dst = full_picture:narrow(1, 1 + (width+1) * (i % 16), width):narrow(                                                                      2, 1 + (width+1) * math.floor(i / 16), width)
		if v[1] then dst:copy(v[1]) end
	end

	local win = gfx.ImageSurface(16*(width+1), 16*(width+1))
	win:writePNG(output)

--[[ for visualization use this instead
	local win = gfx.Window(16*(width+1), 16*(width+1))
	win:blit(full_picture)
--]]
	
end	

main()
