require 'qtwidget'
require 'qttorch'
require 'gfx'
dofile('includes/basic_tools.lua')
dofile('includes/load_data.lua')
dofile('includes/extract_patch.lua')
dofile('includes/count_ferns.lua')
dofile('includes/drawing.lua')

function main()
	local	input = arg[1]
	extractPointInit(10, 10, 1)

	local data = loadData(input)
	local n_points = data[1].pts:size(2)
	list = {}
	for i = 1, n_points do list[i] = 0 end
	for k, d in ipairs(data) do 
		for i = 1, n_points do
			if validPoint(d, i) then
				list[i] = list[i] + 1
			end
		end
		print(k)
	end 
end	

main()
