require 'image'
require 'imgprocessing'

local ep_input, ep_output, ep_isize_inches, ep_min_isize, ep_osize

function extractPointInit(isize_inches, min_isize, osize)
  ep_input = torch.Tensor()
  ep_output = torch.Tensor()
  ep_isize_inches = isize_inches
	ep_min_isize = min_isize
  ep_osize = osize
end

function validPoint(data, index)
	pt = data.pts:select(2, index)
  local inch_per_pixel = pt[6]
	local visible = pt[7] == 1
  isize = math.floor(ep_isize_inches * inch_per_pixel)
	return isize >= ep_min_isize and visible 
end

function extractPoint(data, index)
  local pt = data.pts:select(2, index)
  local img = data.img()

  local inch_per_pixel = pt[6]
  isize = math.floor(ep_isize_inches * inch_per_pixel)
	isize = math.max(isize, 1) -- put something more refined here ?
  ep_input:resize(isize, isize, 1)
  ep_output:resize(ep_osize, ep_osize, 1)

  local x, y = math.round(pt[4]), math.round(pt[5])
  extractPatch(ep_input, img, x, y)
  image.scale(ep_input, ep_output)

  return ep_output
end

function inRange(x, x_min, x_max)
	return math.min(math.max(x_min, x), x_max)
end

function extractPatch(dst, src, x, y)
  -- source boundaries
  local s = dst:size(1)
  local hs = math.floor(s / 2)
  local x_min = inRange(x - hs, 1, src:size(1))
  local y_min = inRange(y - hs, 1, src:size(2)) 
  local x_max = inRange(x + s - hs - 1, 1, src:size(1))
  local y_max = inRange(y + s - hs - 1, 1, src:size(2))
	-- dst boundaries
	local x_shift, y_shift = x_min - x + hs, y_min - y + hs
	-- copy
	dst:zero()
	if x_min < x_max and y_min < y_max then 
  	local src_c = src:narrow(1, x_min, x_max - x_min + 1):narrow(2, y_min, y_max - y_min + 1)
	  local dst_c = dst:narrow(1, 1 + x_shift, x_max - x_min + 1):narrow(2, 1 + y_shift, y_max - y_min + 1)
		dst_c:copy(src_c)
	end
end
