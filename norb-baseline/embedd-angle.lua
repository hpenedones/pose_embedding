require('nn')
require('lab')
-- hugo is testing git
dofile('data.lua')
dofile('CmdLine.lua')
dofile('lush_io.lua')

cmd = torch.CmdLine()

cmd:text()
cmd:text('(c) Ronan Collobert, Hugo Penedones 2011')
cmd:text('Trains a network on the NORB dataset')
cmd:text()
cmd:text()
cmd:text('Misc options:')
cmd:option('-dir', '.', 'subdirectory to save the experiments in')
cmd:option('-iter', 600, 'max number of iterations')
cmd:option('-locn', false, 'local norm instead of global')
cmd:option('-seed', 5776, 'initial random seed')
cmd:option('-lr', 1, 'learning rate')
cmd:option('-wd', 0, 'weight decay')
cmd:option('-nohack', false, 'no linear hack')
cmd:option('-arch', 1, '1-cnn 2-mlp')
cmd:option('-nip', 2, '1 or 2 (stereo) planes for input?')
cmd:option('-maxload', -1, 'max number of loaded train examples')
cmd:option('-freqtest', 1, 'number of training epochs between each test set measurement')
cmd:option('-embedd', false, 'use or not embedding')
cmd:option('-euf', 1, 'embedding update frequency')
cmd:option('-elev', -1, 'if > 0, then limit to this elevation')
cmd:option('-cat', -1, 'if > 0, then limit to this category')

cmd:option('-nhu1', 10, 'number of hidden units 1')
cmd:option('-nhu2', 25, 'number of hidden units 2')
cmd:option('-nhu3', 100, 'number of hidden units 3')
cmd:option('-subs', 1, 'reduce number of samples in the dataset by this factor')
cmd:option('-nooffsets', false, 'align azimuths using correction offsets')

cmd:text()

local params = cmd:parse(arg)

local rundir = cmd:string('experiments', params, {dir=true})
if params.dir ~= '.' then
   rundir = params.dir .. '/' .. rundir
end
params.rundir = rundir
os.execute('mkdir -p ' .. rundir)

cmd:log(rundir .. '/log', params)

random.manualSeed(params.seed)
if not params.nohack then
   print('HACKING')
   dofile('../includes/training_hacks.lua')
end   

function create_network(arch, noutput)
   local net
   local embedd

   if arch == 2 then
      net = nn.Sequential()
      embedd = nn.Sequential()

      embedd:add( nn.Reshape(96*96*params.nip) )
      embedd:add( nn.Linear(96*96*params.nip, params.nhu1) )

      net:add( embedd )
      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu1, noutput) )

      net:get(1):get(2).weightDecay = params.wd
      net:get(3).weightDecay = params.wd

   elseif arch == 21 then
      net = nn.Sequential()
      embedd = nn.Sequential()

      embedd:add( nn.SpatialSubSampling(params.nip, 4, 4, 4, 4) )
      embedd:add( nn.Reshape(24*24*params.nip) )
      embedd:add( nn.Linear(24*24*params.nip, params.nhu1) )

      net:add( embedd )
      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu1, noutput) )

   elseif arch == 22 then
      net = nn.Sequential()
      net:add( nn.SpatialSubSampling(params.nip, 6, 6, 6, 6) )
      net:add( nn.Reshape(16*16*params.nip) )
      net:add( nn.Linear(16*16*params.nip, params.nhu1) )

      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu1, noutput) )

   elseif arch == 10 then
      net = nn.Sequential()
      embedd = nn.Sequential()

      embedd:add( nn.SpatialConvolution(params.nip, params.nhu1, 5, 5, 1, 1) )
      embedd:add( nn.SpatialSubSampling(params.nhu1, 2, 2, 2, 2) )
      embedd:add( nn.HardTanh() )
      embedd:add( nn.SpatialConvolution(params.nhu1, params.nhu2, 5, 5, 1, 1) )
      embedd:add( nn.SpatialSubSampling(params.nhu2, 2, 2, 2, 2) )
      embedd:add( nn.HardTanh() )
      embedd:add( nn.SpatialConvolution(params.nhu2, params.nhu3, 6, 6, 1, 1) )
      embedd:add( nn.SpatialSubSampling(params.nhu3, 2, 2, 2, 2) )
      embedd:add( nn.Reshape(params.nhu3*8*8) )

      net:add( embedd )
      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu3*8*8, noutput) )

   elseif arch == 11 then
      net = nn.Sequential()
      net:add( nn.SpatialConvolution(params.nip, params.nhu1, 5, 5, 1, 1) )
      net:add( nn.SpatialSubSampling(params.nhu1, 4, 4, 4, 4) )
      net:add( nn.HardTanh() )
      net:add( nn.SpatialConvolution(params.nhu1, params.nhu2, 6, 6, 1, 1) )
      net:add( nn.SpatialSubSampling(params.nhu2, 3, 3, 3, 3) )
      net:add( nn.HardTanh() )
      net:add( nn.Reshape(params.nhu2*6*6) )
      net:add( nn.Linear(params.nhu2*6*6, params.nhu3) )
      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu3, noutput) )
   else
      error("unknown architecture")
   end

   return net, embedd
end

--load data
local has_property
if params.elev > 0 or params.cat > 0 then
   function has_property(info, cat)
      local ok = true
      if params.elev > 0 and info[2]*5+30 ~= params.elev then
         ok = false
      end

      if params.cat > 0 and cat+1 ~= params.cat then
         ok = false
      end

      return ok
   end
end
trainDataset = loadDataset('5x46789x9x18x6x2x96x96-training', params.maxload, params.nip, params.subs, params.nooffsets, has_property)
testDataset  = loadDataset('5x01235x9x18x6x2x96x96-testing',  params.maxload, params.nip, 1, params.nooffsets, has_property) -- no subsampling for testing
print('# examples loaded = ' .. trainDataset:size())

if params.locn then
   local mean, std = trainDataset:normalizeLocal()
   testDataset:normalizeLocal(mean, std)
else
   local mean, std = trainDataset:normalizeGlobal()
   testDataset:normalizeGlobal(mean, std)
end

function compute_neighbors_fast()

   print('computing neighbors...')

   -- note: the dataset might contain repeated samples, therefore when we create the inverse index
   -- some indexes might be overwritten and therefore the results are slightly different than the
   -- compute_neighbors_slow, which includes (useless) repeated samples
   inverse_index = {}
   for i=1,trainDataset:size() do
      local s = trainDataset[i] 
      local key =  s.category .. "_" .. s.instance .. "_" .. s.azimuth .. "_" .. s.elevation .. "_" .. s.light
      inverse_index[key] = i 
   end

   local neighbors = {}
   for t=1,trainDataset:size() do
      local neighbors_t = {}
      local sample_t = trainDataset[t]

      -- print('-------')
      -- print(sample_t.category)
      -- print(sample_t.azimuth)
      -- print(sample_t.instance)
      local category = "" .. sample_t.category
      local azimuth = "" .. sample_t.azimuth
      for instance=1,10 do
         for light=1,6 do
            for elevation=30,70,5 do
               local key = category .. "_" .. instance .. "_" .. azimuth .. "_" .. elevation .. "_" .. light   
               local u = inverse_index[key]
               if u then
                  table.insert(neighbors_t, u)
                  -- print(key)
               end
            end
         end
      end
      table.insert(neighbors, neighbors_t)
      -- os.exit(0)
   end
   print('end computing neighbors...')

   function neighbor(idx)
      local neighbors_idx = neighbors[idx]
      local z = random.random() % #neighbors_idx + 1
      --      print(idx, #neighbors_idx, z)
      return neighbors_idx[z]
   end     

   return neighbors
end    
if params.embedd then
   compute_neighbors_fast()
end

local classes = {}
local azimuths = {}
local n = 0
for t=1,trainDataset:size() do
   local azimuth = trainDataset[t].azimuth
   if not azimuths[azimuth] then
      n = n + 1
      azimuths[azimuth] = n
      classes[n] = azimuth
   end
end
print('azimuths found:', n)

-- create model, loss function and training algorithm
network, embedd = create_network(params.arch, n)
network:add( nn.LogSoftMax() )

embedd_network = nn.ParallelTable()
embedd_network:add( embedd )
embedd_network:add( embedd:clone('weight', 'bias') )

criterion = nn.ClassNLLCriterion()
embedd_criterion = nn.L1HingeEmbeddingCriterion(1)

function testNetworkOn(network, criterion, dataset)
   local nerr = 0
   local crit = 0
   local ang = 0 

   for i=1,dataset:size() do
      local example = dataset[i]
      local pred = network:forward(example.input)
      crit = crit + criterion:forward(pred, azimuths[example.azimuth])
      _, pred = lab.max(pred)
      pred = pred[1]

      if pred ~= azimuths[example.azimuth] then
         nerr = nerr + 1
      end

      local diffang = math.abs(example.azimuth - classes[pred])
      ang = ang + math.min(diffang, 360-diffang)
   end
   nerr = nerr/dataset:size()*100
   crit = crit/dataset:size()
   ang = ang/dataset:size()

   return nerr, crit, ang
end

local ntrnerr = 0
local ntrncrt = 0
local ntrnang = 0
function hookExample(example)
   local _, pred = lab.max(network.output)
   pred = pred[1]   
   if pred ~= azimuths[example.azimuth] then
      ntrnerr = ntrnerr + 1
   end
   ntrncrt = ntrncrt + criterion.output
   local diffang = math.abs(example.azimuth - classes[pred])
   ntrnang = ntrnang + math.min(diffang, 360-diffang)
end

local ftrncrt = torch.DiskFile(rundir .. '/train-crt', 'w')
local ftrnerr = torch.DiskFile(rundir .. '/train-err', 'w')
local ftrnang = torch.DiskFile(rundir .. '/train-ang', 'w')
local ftstcrt = torch.DiskFile(rundir .. '/test-crt', 'w')
local ftsterr = torch.DiskFile(rundir .. '/test-err', 'w')
local ftstang = torch.DiskFile(rundir .. '/test-ang', 'w')
local iteration = 0
function hookIteration()
   local nerr, crit, ang
   nerr, crit, ang = ntrnerr/trainDataset:size()*100, ntrncrt/trainDataset:size(), ntrnang/trainDataset:size()
   print(string.format('training error: %.2f%%', nerr))
   print('training criterion: ' .. crit)
   print('training angle: ' .. ang)
   ftrncrt:writeDouble(crit)
   ftrnerr:writeDouble(nerr)
   ftrnang:writeDouble(ang)
   ftrncrt:synchronize()
   ftrnerr:synchronize()
   ftrnang:synchronize()

   if (iteration % params.freqtest == 0) then
      nerr, crit, ang = testNetworkOn(network, criterion, testDataset)
      print(string.format('testing error: %.2f%%', nerr))
      print('testing criterion: ' .. crit)   
      print('testing angle: ' .. ang)
      ftstcrt:writeDouble(crit)
      ftsterr:writeDouble(nerr)
      ftstang:writeDouble(ang)
      ftstcrt:synchronize()
      ftsterr:synchronize()
      ftstang:synchronize()

      -- save model to file
      local file = torch.DiskFile(rundir .. '/model.net', 'w'):binary()
      file:writeObject(network)
      file:close()      
   end
   iteration = iteration + 1
   ntrnerr = 0
   ntrncrt = 0
   ntrnang = 0
end

-- train model
--
local reference_vector = torch.Tensor(2) -- todo: remove hardcoded dimension

local shuffle_idx = lab.randperm(trainDataset:size())
local grad_loss = {torch.Tensor(5), torch.Tensor(5)}
for iter=1,params.iter do

   local total_loss = 0
   local embedd_loss = 0
   for t=1,trainDataset:size() do
      local example = trainDataset[shuffle_idx[t]]

      -- classification
      local loss = criterion:forward(network:forward(example.input), azimuths[example.azimuth])
      total_loss = total_loss + loss
      hookExample(example)

      network:zeroGradParameters()
      network:backward(example.input, criterion:backward(network.output, azimuths[example.azimuth]))
      network:updateParameters(params.lr)


      -- embedding
      if params.embedd then
         local example_neg
         local y
         if t % 2 == 0 then
            example_neg = trainDataset[ neighbor(shuffle_idx[t]) ]
            y = 1
         else
            example_neg = trainDataset[ random.random() % trainDataset:size() + 1 ]
            y = -1
         end

         local input = {example.input, example_neg.input}
         embedd_loss = embedd_loss + embedd_criterion:forward(embedd_network:forward(input), y)
         embedd_network:zeroGradParameters()
         embedd_network:backward(input, embedd_criterion:backward(embedd_network.output, y))
         embedd_network:updateParameters(params.lr/params.euf)         
      end
   end

   print(string.format('current loss = %.2g', total_loss/trainDataset:size()))
   print(string.format('current embedding loss = %.2g', embedd_loss/trainDataset:size()))
   hookIteration()

end

-- save model to file
local file = torch.DiskFile(rundir .. '/model.net', 'w'):binary()
file:writeObject(network)
file:close()   
