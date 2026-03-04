require 'paths'
require 'gfx'

function listFiles(dir)
  local list, files = paths.dir(dir), {}
  for _, f in ipairs(list) do
    if f:match('%.pts$') then
			local file = f:gsub('%.pts$', '')
      table.insert(files, table.concat({dir, '/', file}))
    end
  end
  return files
end

function countFileLines(filename)
  local file, nl = io.open(filename, 'r'), 0
  for line in file:lines() do
    nl = nl + 1
  end
  file:close()
  return nl
end

function loadCam(filename)
  local file, cam = io.open(filename, 'r'), {}
  for line in file:lines() do
    list = line:split()
    name = table.remove(list, 1):lower():gsub('[^%w]', '')
    cam[name] = table.apply(list, tonumber)
  end
  return cam
end

function loadPts(filename)
  local nl, l = countFileLines(filename), 0
  local file = io.open(filename, 'r')
  local points = torch.Tensor(7, nl)
  for line in file:lines() do
    l = l + 1
    p = points:select(2, l)
    t = table.apply(line:split(), tonumber)
    p:copy( lab.new(t) )
  end
  file:close()
  return points
end

local loadImg_img, loadImg_filename = nil, ''
function loadImg(filename)
 	return function() 
 	  if loadImg_filename ~= filename then
		  collectgarbage("collect")	
		  loadImg_filename = filename
		  loadImg_img = gfx.loadPNG(filename, 1):unfold(1, 1, 1)
			loadImg_img:mul(255) 	
	  end
	  return loadImg_img
	end
end

function loadDatum(filename)
  local c = loadCam(filename .. '.cam')
  local i = loadImg(filename .. '.white.png')
  local p = loadPts(filename .. '.pts')
	return {cam=c, img=i, pts=p, file=filename}
end

function loadData(dir)
  local files, data = listFiles(dir), {}
  for _, f in ipairs(files) do
    table.insert(data, loadDatum(f))
  end
  return data
end
