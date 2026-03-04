require 'nn'
require 'qtwidget'
require 'qttorch'

dofile('CmdLine.lua')
dofile('data.lua')
dofile('L2Norm.lua')
dofile('lush_io.lua')

cmd = torch.CmdLine()

cmd:text()
cmd:text('(c) Ronan Collobert, Hugo Penedones 2011')
cmd:text('Trains a network on the NORB dataset')
cmd:text()
cmd:text()
cmd:text('Arguments:')
cmd:argument('-model', 'the model')
cmd:text()
cmd:text('Misc options:')
cmd:option('-maxdisp', 100, 'max number of loaded train examples')
cmd:option('-maxload', -1, 'max number of loaded train examples')
cmd:option('-azimuth', -1, 'azimuth to be displayed')
cmd:option('-elevation', -1, 'elevation to be displayed')
cmd:option('-category', -1, 'category to be displayed')
cmd:text()

local params = cmd:parse(arg)

local net = torch.DiskFile(params.model):binary():readObject()

trainDataset = loadDataset('5x46789x9x18x6x2x96x96-training', params.maxload, 2, 1)
testDataset  = loadDataset('5x01235x9x18x6x2x96x96-testing',  params.maxload, 2, 1) -- no subsampling for testing

local ndisp = math.ceil(math.sqrt(params.maxdisp))

wintrn = qtwidget.newwindow(ndisp*100, ndisp*100, 'train')
wintst = qtwidget.newwindow(ndisp*100, ndisp*100, 'test')

function img(tensor)
   tensor = torch.Tensor():resizeAs(tensor:select(3,1)):copy(tensor:select(3, 1))
   tensor:add(-tensor:min())
   if tensor:max() ~= 0 then
      tensor:div(tensor:max())
   end
   local image = qt.QImage.fromTensor(tensor)
   return image
end

function disp(win, dataset, params)
   local n = 0
   for i=1,dataset:size() do
      local example = dataset[i]
      local valid = true
      if params.azimuth >= 0 and params.azimuth ~= example.azimuth then
         valid = false
      end
      if params.elevation >= 0 and params.elevation ~= example.elevation then
         valid = false
      end
      if params.category > 0 and params.category ~= example.category then
         valid = false
      end
      if valid then
         n = n + 1
         local x = n % ndisp
         local y = (n-x) / ndisp
         win:image(x*100, y*100, img(example.input))         
         print(example.category, example.azimuth, example.elevation)
      end
      if n == params.maxdisp then
         break
      end
   end
end

disp(wintrn, trainDataset, params)
disp(wintst, testDataset, params)
