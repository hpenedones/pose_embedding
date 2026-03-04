require 'torch'
require 'qtwidget'
require 'qttorch'
require 'gfx'

local scale = 0.8

local max_shift = 5
local max_zoom = 1.1
local flip_prob = 0.05

local letter_image = torch.Tensor()



function flip_noise(v)

	if (random.uniform(0,1) < flip_prob) then
		return 1 - v
	end

	return v
end

-- the black pixels (matrix[i][j] == 0) have weight whereas the white pixels don't
function center_of_mass( matrix )

	local x_center, y_center, mass = 0, 0, 0
	
	for j=1,matrix:size(2) do
		for i=1,matrix:size(1) do
		
			local weight =  (1-matrix[i][j])
			x_center = x_center + (i-.5) * weight
			y_center = y_center + (j-.5) * weight

			mass = mass + weight
		end
	end

	return x_center/mass , y_center/mass, mass
end


function centerOfLetter(letter, size, my_scale)
	
	letter_image:resize(size, size)
	local painter = qt.QtLuaPainter(size, size, true)
	
	painter:translate(size/2, size/2)
--	painter:rotate(angle)
	painter:setcolor("black")
	painter:setfont(qt.QFont{serif=true, size=size*my_scale})
	painter:show(letter, -size/2, -size/2, size, size, "AlignCenter")
	painter:image():toTensor(letter_image)	
	
	return center_of_mass( letter_image )
end


function drawLetter(letter, size, angle, apply_perturbations)

	-- letter_image:resize(size, size)
	local letter_image = torch.Tensor(size, size)
	
	local painter = qt.QtLuaPainter(size, size, true)
	
	local my_scale = scale
	
	if ( apply_perturbations ) then 
		local random_zoom = random.uniform(1/max_zoom, max_zoom)	
		my_scale = my_scale * random_zoom
	end

	local x_center, y_center = centerOfLetter(letter, size, my_scale)

	local shift_x, shift_y = 0 , 0 
	if (apply_perturbations ) then 	
		shift_x = -max_shift + random.random() % (2*max_shift+1)
		shift_y = -max_shift + random.random() % (2*max_shift+1)
	end

	painter:translate(size/2, size/2)
	painter:rotate(angle)
	painter:setcolor("black")
	painter:setfont(qt.QFont{serif=true, size=size*my_scale})
	painter:show(letter, -x_center + shift_x, -y_center + shift_y, size, size, "AlignCenter")
	painter:image():toTensor(letter_image)

	
	if (apply_perturbations) then
		letter_image:apply(flip_noise)
	end
	
	return letter_image
end
