require 'nn'
dofile('L2Norm.lua')

local vsz = 1000
local rundir = arg[1]
local maxload = tonumber(arg[2]) or -1
local layeridx = tonumber(arg[3])

dofile('data.lua')
dofile('lush_io.lua')
dofile('L2Norm.lua')

local f = torch.DiskFile(rundir .. '/model.net'):binary()
network = f:readObject()
f:close()

dataset = loadDataset('5x46789x9x18x6x2x96x96-training', maxload, 2, 1)
local mean, std = dataset:normalizeGlobal()

function select(example)
--   return true
   return (example.category == 1) --or example.category == 2)-- and example.instance == 5
end

if not layeridx then
   layeridx = network:size()-4 -- skip Linear,Reshape(2,5),L2Norm,LogSoftMax
end
print('we embedd layer ' .. layeridx .. ':', network:get(layeridx))
local embedd = network:get(layeridx).output

local dim = embedd:size(1)
local nex = 0
for t=1,dataset:size() do
   local example = dataset[t]
   if select(example)then
      nex = nex + 1
   end
end

print('embedding size', dim)
print('number of examples', nex)

local embedds = torch.Tensor(dim, nex)
local idxs = torch.Tensor(nex)

nex = 0
for t=1,dataset:size() do
   local example = dataset[t]
   if select(example) then
      nex = nex + 1
      network:forward(example.input)
      embedds:select(2, nex):copy(embedd)
      idxs[nex] = t
   end
end

local mean = lab.mean(embedds, 2)
mean = mean:select(2, 1)

for i=1,nex do
   embedds:select(2, i):add(-1, mean)
end

local var = torch.Tensor(dim, dim):zero()
var:addT2dotT2(1, embedds, embedds:t())
var:div(nex)
   
local f = torch.DiskFile('variance', 'w'):binary()
f:writeDouble(var:storage())
f:close()

print('running octave...')
os.execute('octave -q pca.m')
print('... ok')

print('read projection...')
local f = torch.DiskFile('projection'):binary()
local s = f:readDouble(dim*dim)
local p = torch.Tensor(s, 1, dim, -1, dim, -1)
f:close()
print('...ok')

-- print('print now')
-- local z = p*var*p:t()
-- print(z:select(2, 1))
-- print(z:select(2, 2))
-- print(z:select(2, 3))
-- os.exit(0)

p = p:narrow(1, 1, 2)

local coord = torch.Tensor(2, nex)
coord:zero()
coord:addT2dotT2(1, p, embedds)

coord:add(-coord:min())
coord:div(coord:max())
coord:mul(vsz)

require 'qtwidget'
require 'qttorch'

local colors = {{r=1, g=0, b=0},
                {r=0, g=0, b=1},
                {r=0, g=1, b=0},
                {r=1, g=1, b=0},
                {r=0, g=1, b=1}}

local win = qtwidget.newwindow(vsz, vsz)
for i=1,nex do
   local img = torch.Tensor(96,96):copy(dataset[idxs[i]].input:select(3, 1))
   
   local imgrgba = torch.Tensor(96, 96, 4)
   for j=1,3 do
      imgrgba:select(3, j):copy(img)
   end
   imgrgba:select(3, 4):map(img, function(x, z)
                                    if z > 0 then
                                       return 1
                                    else
                                       return 0
                                    end
                                 end)
   
   imgrgba:add(-img:min())
   imgrgba:div(img:max())
   
   -- local image = qt.QImage.fromTensor(imgrgba)
   -- win:image(coord[1][i], coord[2][i], 25, 25, image)
   
   win:setcolor(colors[dataset[idxs[i]].category])
   win:gsave()
   win:translate(coord[1][i], coord[2][i])
   win:rotate(dataset[idxs[i]].azimuth)
   win:moveto(0,0)
   win:lineto(10, 10)
   win:stroke()
   win:grestore()   
end

win:write(rundir .. '/embeddings.png')
