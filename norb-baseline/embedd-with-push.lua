require('nn')
require('lab')
-- hugo is testing git
dofile('data.lua')
dofile('CmdLine.lua')
dofile('lush_io.lua')
dofile('L2Norm.lua')
dofile('AngleCriterion.lua')
dofile('Atan2Criterion.lua')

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
cmd:option('-minnorm', 0, 'min norm for cosine')
cmd:option('-nohack', false, 'no linear hack')
cmd:option('-noclass', false, 'do not update network for classification')
cmd:option('-l2', false, 'use l2 norm layer')
cmd:option('-atan2', false, 'use atan2 criterion instead of cosine')
cmd:option('-arch', 1, '1-cnn 2-mlp')
cmd:option('-nip', 2, '1 or 2 (stereo) planes for input?')
cmd:option('-maxload', -1, 'max number of loaded train examples')
cmd:option('-euf', 1, 'embedding update frequency')
cmd:option('-emg', 0.2, 'embedding margin')
cmd:option('-erd', false, 'random embedding')
cmd:option('-noembedd', false, 'use or not embedding')
cmd:option('-push', false, 'use the push-pull with (my) neighbors')
cmd:option('-nopush', false, 'do not push in the embedding (only pull)')
cmd:option('-freqtest', 1, 'number of training epochs between each test set measurement')

cmd:option('-nhu1', 10, 'number of hidden units 1')
cmd:option('-nhu2', 25, 'number of hidden units 2')
cmd:option('-nhu3', 100, 'number of hidden units 3')
cmd:option('-subs', 1, 'reduce number of samples in the dataset by this factor')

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

function create_network(arch, hu, s)
   local net
   local embedd

   if arch == 2 then
      net = nn.Sequential()
      embedd = nn.Sequential()

      embedd:add( nn.Reshape(96*96*params.nip) )
      embedd:add( nn.Linear(96*96*params.nip, params.nhu1) )

      net:add( embedd )
      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu1, 2*5) )
      net:add( nn.Reshape(2,5))

   elseif arch == 21 then
      net = nn.Sequential()
      net:add( nn.SpatialSubSampling(params.nip, 4, 4, 4, 4) )
      net:add( nn.Reshape(24*24*params.nip) )
      net:add( nn.Linear(24*24*params.nip, params.nhu1) )

      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu1, 2*5) )
      net:add( nn.Reshape(2,5))

   elseif arch == 22 then
      net = nn.Sequential()
      net:add( nn.SpatialSubSampling(params.nip, 6, 6, 6, 6) )
      net:add( nn.Reshape(16*16*params.nip) )
      net:add( nn.Linear(16*16*params.nip, params.nhu1) )

      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu1, 2*5) )
      net:add( nn.Reshape(2,5))

   elseif arch == 10 then
      net = nn.Sequential()

      net:add( nn.SpatialConvolution(params.nip, params.nhu1, 5, 5, 1, 1) )
      net:add( nn.SpatialSubSampling(params.nhu1, 2, 2, 2, 2) )
      net:add( nn.HardTanh() )
      net:add( nn.SpatialConvolution(params.nhu1, params.nhu2, 5, 5, 1, 1) )
      net:add( nn.SpatialSubSampling(params.nhu2, 2, 2, 2, 2) )
      net:add( nn.HardTanh() )
      net:add( nn.SpatialConvolution(params.nhu2, params.nhu3, 6, 6, 1, 1) )
      net:add( nn.SpatialSubSampling(params.nhu3, 2, 2, 2, 2) )
      net:add( nn.Reshape(params.nhu3*8*8) )

      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu3*8*8, 2*5) )
      net:add( nn.Reshape(2,5))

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
      net:add( nn.Linear(params.nhu3, 2*5) )
      net:add( nn.LogSoftMax() )
   else
      error("unknown architecture")
   end

   return net, embedd
end

--load data
trainDataset = loadDataset('5x46789x9x18x6x2x96x96-training', params.maxload, params.nip, params.subs)
testDataset  = loadDataset('5x01235x9x18x6x2x96x96-testing',  params.maxload, params.nip, 1) -- no subsampling for testing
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
if params.push then
   compute_neighbors_fast()
end

-- create model, loss function and training algorithm
network, push = create_network(params.arch)
embedd_network = network:clone('weight', 'bias')
network:add( nn.L2Norm() )
network:add( nn.LogSoftMax() )

push_network = nn.ParallelTable()
push_network:add( push )
push_network:add( push:clone('weight', 'bias') )
push_criterion = nn.L1HingeEmbeddingCriterion(1)

criterion = nn.ClassNLLCriterion()
if params.atan2 then
   print('using atan2 criterion')
   embedd_criterion = nn.Atan2Criterion()
else
   embedd_criterion = nn.AngleCriterion(params.minnorm)
end

function angle(x, y)
   local a = math.atan2(y, x)
   if a < 0 then
      a = a + 2*math.pi
   end
   return a/(2*math.pi)*360
end

function testNetworkOn(network, embedd_network, criterion, embedd_criterion, dataset)
   local nerr = 0
   local crit = 0
   local embedd_crit = 0
   local ang = 0 
   local reference_vector = torch.Tensor(2)

   for i=1,dataset:size() do
      local example = dataset[i]
      local pred = network:forward(example.input)
      crit = crit + criterion:forward(pred, example.category)
      _, pred = lab.max(pred)
      pred = pred[1]

      if pred ~= example.category then
         nerr = nerr + 1
      end

      -- check angle
      local vec = network:get(network:size()-2).output:select(2, example.category)
      local diffang = math.abs(example.azimuth - (angle(vec[1], vec[2]) % 180))
      ang = ang + math.min(diffang, 360-diffang)

      -- check embedding
      local angle_in_radians = 2*math.pi*(example.azimuth / 360)
      reference_vector[1] = math.cos(angle_in_radians)
      reference_vector[2] = math.sin(angle_in_radians)
      local y = { example.category, reference_vector} 
      embedd_crit = embedd_crit + embedd_criterion:forward(embedd_network:forward(example.input), y)

   end
   nerr = nerr/dataset:size()*100
   crit = crit/dataset:size()
   embedd_crit = embedd_crit/dataset:size()
   ang  = ang /dataset:size()

   return nerr, crit, embedd_crit, ang
end

local ntrnerr = 0
local ntrncrt = 0
local ntrnembcrt = 0
local ntrnang = 0
local ntrnpush = 0
function hookExample(example)
   local vec = network:get(network:size()-2).output:select(2, example.category)
   local _, pred = lab.max(network.output)
   pred = pred[1]   
   if pred ~= example.category then
      ntrnerr = ntrnerr + 1
   end
   ntrncrt = ntrncrt + criterion.output
   if not params.noembedd then
      ntrnembcrt = ntrnembcrt + embedd_criterion.output
   end

   local diffang = math.abs(example.azimuth - (angle(vec[1], vec[2]) % 180))
   ntrnang = ntrnang + math.min(diffang, 360-diffang)

   if params.push then
      ntrnpush = ntrnpush + push_criterion.output
   end
end

local ftrncrt = torch.DiskFile(rundir .. '/train-crt', 'w')
local ftrnembcrt = torch.DiskFile(rundir .. '/train-emb-crt', 'w')
local ftrnerr = torch.DiskFile(rundir .. '/train-err', 'w')
local ftrnang = torch.DiskFile(rundir .. '/train-ang', 'w')
local ftstcrt = torch.DiskFile(rundir .. '/test-crt', 'w')
local ftstembcrt = torch.DiskFile(rundir .. '/test-emb-crt', 'w')
local ftsterr = torch.DiskFile(rundir .. '/test-err', 'w')
local ftstang = torch.DiskFile(rundir .. '/test-ang', 'w')
local iteration = 0
function hookIteration()
   local nerr = ntrnerr/trainDataset:size()*100
   local crit = ntrncrt/trainDataset:size()
   local embcrit = ntrnembcrt/trainDataset:size()
   local ang = ntrnang/trainDataset:size()
   local push = ntrnpush/trainDataset:size()

   print(string.format('training error: %.2f%%', nerr))
   print('training criterion: ' .. crit)
   print('training embedding loss: ' .. embcrit)
   print('training push loss: ' .. push)

   ftrncrt:writeDouble(crit)
   ftrnembcrt:writeDouble(embcrit)
   ftrnerr:writeDouble(nerr)
   ftrnang:writeDouble(ang)
   ftrncrt:synchronize()
   ftrnembcrt:synchronize()
   ftrnerr:synchronize()
   ftrnang:synchronize()

   if (iteration % params.freqtest == 0) then
      nerr, crit, embcrit, ang = testNetworkOn(network, embedd_network, criterion, embedd_criterion, testDataset)
      print(string.format('testing error: %.2f%%', nerr))
      print('testing criterion: ' .. crit)   
      print('testing embedding loss: ' .. embcrit)   

      ftstcrt:writeDouble(crit)
      ftstembcrt:writeDouble(embcrit)
      ftsterr:writeDouble(nerr)
      ftstang:writeDouble(ang)
      ftstcrt:synchronize()
      ftstembcrt:synchronize()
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
   ntrnembcrt = 0
   ntrnang = 0
   ntrnpush = 0
end

-- train model
--
local reference_vector = torch.Tensor(2) -- todo: remove hardcoded dimension

local shuffle_idx = lab.randperm(trainDataset:size())
local grad_loss = {torch.Tensor(5), torch.Tensor(5)}
for iter=1,params.iter do

   for t=1,trainDataset:size() do
      local example = trainDataset[shuffle_idx[t]]

      -- classification
      criterion:forward(network:forward(example.input), example.category)

      if not params.noclass then
         network:zeroGradParameters()
         network:backward(example.input, criterion:backward(network.output, example.category))
         network:updateParameters(params.lr)
      end

      -- embedding
      if not params.noembedd then
         local angle_in_radians = 2*math.pi*(example.azimuth / 360)
         reference_vector[1] = math.cos(angle_in_radians)
         reference_vector[2] = math.sin(angle_in_radians)
         local y = {example.category, reference_vector} 
         
         embedd_criterion:forward(embedd_network:forward(example.input), y)
         embedd_network:zeroGradParameters()
         local grad_criterion =  embedd_criterion:backward(embedd_network.output, y)
         embedd_network:backward(example.input, grad_criterion)
         embedd_network:updateParameters(params.lr ) -- embedd_network.output[1]:size(1))
      end

      -- embedding with push
      if params.push then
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
         push_criterion:forward(push_network:forward(input), y)
         push_network:zeroGradParameters()
         push_network:backward(input, push_criterion:backward(push_network.output, y))
         push_network:updateParameters(params.lr/params.euf)         
      end

      hookExample(example)

   end

   hookIteration()

end

-- save model to file
local file = torch.DiskFile(rundir .. '/model.net', 'w'):binary()
file:writeObject(network)
file:close()   
