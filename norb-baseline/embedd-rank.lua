require('nn')
require('lab')

-- testing git from ronan

dofile('data.lua')
dofile('CmdLine.lua')
dofile('lush_io.lua')
dofile('L2Norm.lua')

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
cmd:option('-nohack', false, 'no linear hack')
cmd:option('-l2', false, 'use l2 norm layer')
cmd:option('-noclass', false, 'no classification update')
cmd:option('-arch', 1, '1-cnn 2-mlp')
cmd:option('-nip', 2, '1 or 2 (stereo) planes for input?')
cmd:option('-maxload', -1, 'max number of loaded train examples')
cmd:option('-euf', 1, 'embedding update frequency')
cmd:option('-emg', 0.2, 'embedding margin')
cmd:option('-erd', false, 'random embedding')
cmd:option('-noembedd', false, 'use or not embedding')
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

   if arch == 2 then
      net = nn.Sequential()

      net:add( nn.Reshape(96*96*params.nip) )
      net:add( nn.Linear(96*96*params.nip, params.nhu1) )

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
      net:add( nn.Reshape(2,5))
   else
      error("unknown architecture")
   end

   return net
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

function compute_neighbors()

   print('computing neighbors...')
   local neighbors = {}
   for t=1,trainDataset:size() do
      local neighbors_t = {}
      local sample_t = trainDataset[t]

      for u=1,trainDataset:size() do
         local sample_u = trainDataset[u]

         if sample_t.category == sample_u.category and
            sample_t.instance == sample_u.instance and
            math.abs(sample_t.azimuth - sample_u.azimuth) < 30 then
            table.insert(neighbors_t, u)
         end
      end
      table.insert(neighbors, neighbors_t)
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
      local prefix =  sample_t.category .. "_" .. sample_t.instance .. "_"
      for light=1,6 do
         local start_elevation = 30 
         local end_elevation = 70
         for elevation=start_elevation,end_elevation,5 do
            for azim=0,340,20 do
               local key = prefix .. azim .. "_" .. elevation .. "_" .. light   
               local u = inverse_index[key]
               if u then
                  table.insert(neighbors_t, u)
               end
            end
         end
      end

      table.insert(neighbors, neighbors_t)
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
if not params.noembedd then
   compute_neighbors_fast()
end


-- create model, loss function and training algorithm
network = create_network(params.arch)

embedd_network = nn.ParallelTable()
embedd_network:add(network:clone('weight', 'bias')) -- clone pour etre sur que pas bordel avec le add ci-dessous
embedd_network:add(network:clone('weight', 'bias'))
network:add( nn.L2Norm() )
network:add( nn.LogSoftMax() )

criterion = nn.ClassNLLCriterion()

function angle(x, y)
   local a = math.atan2(y, x)
   if a < 0 then
      a = a + 2*math.pi
   end
   return a/(2*math.pi)*360
end

function testNetworkOn(network, criterion, dataset)
   local nerr = 0
   local crit = 0
   local ang = 0 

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
      local diffang = math.abs(example.azimuth - angle(vec[1], vec[2]))
      ang = ang + math.min(diffang, 360-diffang)
   end
   nerr = nerr/dataset:size()*100
   crit = crit/dataset:size()
   ang  = ang /dataset:size()

   return nerr, crit, ang
end

local ntrnerr = 0
local ntrncrt = 0
local ntrnang = 0
function hookExample(example)
   local vec = network:get(network:size()-2).output:select(2, example.category)
   local _, pred = lab.max(network.output)
   pred = pred[1]   
   if pred ~= example.category then
      ntrnerr = ntrnerr + 1
   end
   ntrncrt = ntrncrt + criterion.output

   local diffang = math.abs(example.azimuth - angle(vec[1], vec[2]))
   ntrnang = ntrnang + math.min(diffang, 360-diffang)
end

local ftrnang = torch.DiskFile(rundir .. '/train-ang', 'w')
local ftrncrt = torch.DiskFile(rundir .. '/train-crt', 'w')
local ftrnerr = torch.DiskFile(rundir .. '/train-err', 'w')
local ftstcrt = torch.DiskFile(rundir .. '/test-crt', 'w')
local ftsterr = torch.DiskFile(rundir .. '/test-err', 'w')
local ftstang = torch.DiskFile(rundir .. '/test-ang', 'w')
local iteration = 0
function hookIteration()
   local nerr, crit, ang
   nerr, crit, ang = ntrnerr/trainDataset:size()*100, ntrncrt/trainDataset:size(), ntrnang/trainDataset:size()
   print(string.format('training error: %.2f%%', nerr))
   print('training criterion: ' .. crit)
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
local grad_loss = {torch.Tensor(2,5), torch.Tensor(2,5)}
for iter=1,params.iter do

   local total_loss = 0
   local total_embedd_loss = 0
   for t=1,trainDataset:size() do
      local example_pos = trainDataset[shuffle_idx[t]]

      -- classification
      local loss = criterion:forward(network:forward(example_pos.input), example_pos.category)
      total_loss = total_loss + loss
      hookExample(example_pos)

      if not params.noclass then
         network:zeroGradParameters()
         network:backward(example_pos.input, criterion:backward(network.output, example_pos.category))
         network:updateParameters(params.lr)
      end

      -- embedding
      if not params.noembedd then
         local example_neg = trainDataset[ neighbor(shuffle_idx[t]) ]
         assert(example_neg.category == example_pos.category)
         
         local angle_in_radians = 2*math.pi*(example_pos.azimuth / 360)
         reference_vector[1] = math.cos(angle_in_radians)
         reference_vector[2] = math.sin(angle_in_radians)
         
         local input = {example_pos.input, example_neg.input}
         local output = embedd_network:forward(input)
         
         local embedd_loss = 1 - output[1]:select(2, example_pos.category):dot(reference_vector)
                               + output[2]:select(2, example_neg.category):dot(reference_vector)
      
         if embedd_loss > 0 then
            total_embedd_loss = total_embedd_loss + embedd_loss
            
            grad_loss[1]:zero()
            grad_loss[2]:zero()
            grad_loss[1]:select(2, example_pos.category):add(-1, reference_vector)
            grad_loss[2]:select(2, example_neg.category):add( 1, reference_vector)
            
            embedd_network:zeroGradParameters()
            embedd_network:backward(input, grad_loss)
            embedd_network:updateParameters(params.lr/params.euf)
         end
      end
   end

   print(string.format('current loss = %.2g', total_loss/trainDataset:size()))
   print(string.format('current embedding loss = %g', total_embedd_loss/trainDataset:size()))
   hookIteration()
end

-- save model to file
local file = torch.DiskFile(rundir .. '/model.net', 'w'):binary()
file:writeObject(network)
file:close()   
