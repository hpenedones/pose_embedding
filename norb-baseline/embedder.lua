require('nn')
require('lab')

-- required to run experiments with Idiap's Sun grid
local fullpath = '/idiap/home/hpenedo/source/twoplusone/norb-baseline/'

dofile(fullpath .. 'data.lua')
dofile(fullpath .. 'CmdLine.lua')
dofile(fullpath .. 'lush_io.lua')

cmd = torch.CmdLine()

cmd:text()
cmd:text('(c) Ronan Collobert, Hugo Penedones 2011')
cmd:text('Trains a network on the NORB dataset')
cmd:text()
cmd:text()
cmd:text('Misc options:')
cmd:option('-dir', '.', 'subdirectory to save the experiments in')
cmd:option('-iter', 400, 'max number of iterations')
cmd:option('-locn', false, 'local norm instead of global')
cmd:option('-seed', 5776, 'initial random seed')
cmd:option('-lr', 1, 'learning rate')
cmd:option('-nohack', false, 'no linear hack')
cmd:option('-arch', 1, '1-cnn 2-mlp')
cmd:option('-nip', 2, '1 or 2 (stereo) planes for input?')
cmd:option('-maxload', -1, 'max number of loaded train examples')

cmd:option('-nhu1', 10, 'number of hidden units 1')
cmd:option('-nhu2', 25, 'number of hidden units 2')
cmd:option('-nhu3', 100, 'number of hidden units 3')
cmd:option('-subs', 1, 'reduce number of samples in the dataset by this factor')
cmd:option('-noemb', false, 'don\' train embedder')
cmd:option('-notune', false, 'don\'t fine tune embedder')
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
   dofile(fullpath .. '../includes/training_hacks.lua')
end   



function create_network()

    if params.locn then
       local mean, std = trainDataset:normalizeLocal()
       testDataset:normalizeLocal(mean, std)
    else
       local mean, std = trainDataset:normalizeGlobal()
       testDataset:normalizeGlobal(mean, std)
    end


    if params.arch == 10 then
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
    else
            print "unknown architecture"
    end

    return net
end

--load data
trainDataset = loadDataset('5x46789x9x18x6x2x96x96-training', params.maxload, params.nip, params.subs)
testDataset  = loadDataset('5x01235x9x18x6x2x96x96-testing',  params.maxload, params.nip, params.subs)
trainDataset:set_embedding_sampling()
testDataset:set_embedding_sampling()
print('# examples loaded = ' .. trainDataset:size())

-- create model, loss function and training algorithm
network = create_network(params.arch)
two_nets = nn.ParallelTable()
two_nets:add(network)
two_nets:add(network:clone('bias', 'weight'))

criterion = nn.L1HingeEmbeddingCriterion()


local sto = nn.StochasticGradient(two_nets, criterion)
sto.learningRate = params.lr
sto.maxIteration = params.iter

function testNetworkOn(network, criterion, dataset)
   local crit = 0
   for i=1,dataset:size() do
      local example = dataset[i]
      local pred = network:forward(example[1])
      crit = crit + criterion:forward(pred, example[2])
   end
   crit = crit/dataset:size()

   return crit
end

local ntrncrt = 0
function sto:hookExample(example)
   ntrncrt = ntrncrt + criterion.output
end

-- [[
local ftrncrt = torch.DiskFile(rundir .. '/train-emb-crt', 'w')
local ftstcrt = torch.DiskFile(rundir .. '/test-emb-crt', 'w')
function sto:hookIteration()
   local crit
   crit = ntrncrt/trainDataset:size()
   print('training criterion: ' .. crit)
   ftrncrt:writeDouble(crit)
   ftrncrt:synchronize()

   crit = testNetworkOn( two_nets, criterion, testDataset)
   print('testing criterion: ' .. crit)   
   ftstcrt:writeDouble(crit)
   ftstcrt:synchronize()

   ntrncrt = 0
end
--]]

-- train embedder
if not params.noemb then
	sto:train(trainDataset)
end

-- save model to file
local file = torch.DiskFile(rundir .. '/embedder.net', 'w'):binary()
file:writeObject(network)
file:close()   



-- now we move to the classification task
trainDataset:set_classification_sampling()
testDataset:set_classification_sampling()   

if params.notune then
	network.updateParameters = function()  end
end
classifier = nn.Sequential()
classifier:add(network)
classifier:add( nn.Linear(params.nhu3*8*8, 5) )
classifier:add( nn.LogSoftMax() )    

 
criterion = nn.ClassNLLCriterion()
local sto = nn.StochasticGradient(classifier, criterion)
sto.learningRate = params.lr
sto.maxIteration = params.iter

function testNetworkOn(network, criterion, dataset)
   local nerr = 0
   local crit = 0
   for i=1,dataset:size() do
      local example = dataset[i]
      local pred = network:forward(example[1])
      crit = crit + criterion:forward(pred, example[2])
      _, pred = lab.max(pred)
      pred = pred[1]

      if pred ~= example[2] then
         nerr = nerr + 1
      end
   end
   nerr = nerr/dataset:size()*100
   crit = crit/dataset:size()

   return nerr, crit
end

local ntrnerr = 0
local ntrncrt = 0
function sto:hookExample(example)
   local _, pred = lab.max(classifier.output)
   pred = pred[1]   
   if pred ~= example[2] then
      ntrnerr = ntrnerr + 1
   end
   ntrncrt = ntrncrt + criterion.output        
end

local ftrncrt = torch.DiskFile(rundir .. '/train-crt', 'w')
local ftrnerr = torch.DiskFile(rundir .. '/train-err', 'w')
local ftstcrt = torch.DiskFile(rundir .. '/test-crt', 'w')
local ftsterr = torch.DiskFile(rundir .. '/test-err', 'w')
function sto:hookIteration()
   local nerr, crit
   nerr, crit = ntrnerr/trainDataset:size()*100, ntrncrt/trainDataset:size()
   print(string.format('training error: %.2f%%', nerr))
   print('training criterion: ' .. crit)
   ftrncrt:writeDouble(crit)
   ftrnerr:writeDouble(nerr)
   ftrncrt:synchronize()
   ftrnerr:synchronize()

   nerr, crit = testNetworkOn(classifier, criterion, testDataset)
   print(string.format('testing error: %.2f%%', nerr))
   print('testing criterion: ' .. crit)   
   ftstcrt:writeDouble(crit)
   ftsterr:writeDouble(nerr)
   ftstcrt:synchronize()
   ftsterr:synchronize()

   ntrnerr = 0
   ntrncrt = 0
end

-- train model
sto:train(trainDataset)

-- save model to file
local file = torch.DiskFile(rundir .. '/classifier.net', 'w'):binary()
file:writeObject(network)
file:close()      



