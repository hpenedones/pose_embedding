require 'qtwidget'
require 'qttorch'
dofile('includes/basic_tools.lua')
dofile('includes/load_data.lua')
dofile('includes/extract_patch.lua')
--dofile('includes/count_ferns.lua')
dofile('includes/drawing.lua')

function main()
	input = arg[1]
	output = arg[2]	
	extractPointInit(10, 10, 0)

	local data = loadDatum(input)

	-- select a random subset of 10 pts
	local points = listValidPoints(data)
	table.shuffle(points)

	-- draw image on window
	local img = data.img()
	local w, h = img:size(1), img:size(2)
	local win = qtwidget.newwindow(w, h)
	local qimg = qImg(img) 	
	win:image(0, 0, qimg)
	win:setfont(qt.QFont{size=15})
	for i = 1, math.min(10, #points) do 
		local p = points[i]
		local pt = data.pts:select(2, p) 
		local x, y, inch_per_pixel = pt[4], pt[5], pt[6]
		local s = math.floor(ep_isize_inches * inch_per_pixel)
		local hs = math.floor(s / 2)
		drawBox(win, x - hs, y - hs, s, s, p)
	end
end	

main()
