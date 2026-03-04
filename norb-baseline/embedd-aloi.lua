require('nn')
require('lab')
-- hugo is testing git
dofile('data-aloi.lua')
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
cmd:option('-maxload', -1, 'max number of loaded train examples')
cmd:option('-euf', 1, 'embedding update frequency')
cmd:option('-emg', 0.2, 'embedding margin')
cmd:option('-erd', false, 'random embedding')
cmd:option('-noembedd', false, 'use or not embedding')
cmd:option('-freqtest', 1, 'number of training epochs between each test set measurement')
cmd:option('-freqval', 1, 'number of training epochs between each validation set measurement')

cmd:option('-nhu1', 10, 'number of hidden units 1')
cmd:option('-nhu2', 25, 'number of hidden units 2')
cmd:option('-nhu3', 100, 'number of hidden units 3')
cmd:option('-subs', 1, 'reduce number of samples in the dataset by this factor')
cmd:option('-nooffsets', false, 'align azimuths using correction offsets')
cmd:option('-valinst', 10, 'instance number of object to leave for validation set')
cmd:text()

local params = cmd:parse(arg)
params.nip = 1
params.nb_classes = 100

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

function create_network(arch)
   local net

   if arch == 2 then
      net = nn.Sequential()

      net:add( nn.Reshape(96*72*params.nip) )
      net:add( nn.Linear(96*72*params.nip, params.nhu1) )

      net:add( nn.HardTanh() )
      net:add( nn.Linear(params.nhu1, 2*params.nb_classes) )
      net:add( nn.Reshape(2,params.nb_classes))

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

   return net
end


function is_training(azim, obj)
    if azim % 90 == 0 then 
        return true
    else
        return false
    end
end

function is_validation(azim, obj)

    if (not is_training(azim, obj)) and azim % 10 == 0 then
        return true
    else
        return false
    end
end

function is_test(azim, obj)

    if (not is_training(azim, obj)) and (not is_validation(azim, obj)) then
        return true
    else
        return false
    end
end


trainDataset = loadDataset(params.maxload, params.subs, is_training)
validDataset = loadDataset(params.maxload, params.subs, is_validation)
testDataset  = loadDataset(params.maxload, params.subs, is_test) 
print('#train  = ' .. trainDataset:size())
print('#valid  = ' .. validDataset:size())
print('#test   = ' .. testDataset:size())

if params.locn then
   local mean, std = trainDataset:normalizeLocal()
   validDataset:normalizeLocal(mean, std)
   testDataset:normalizeLocal(mean, std)
else
   local mean, std = trainDataset:normalizeGlobal()
   validDataset:normalizeGlobal(mean, std)
   testDataset:normalizeGlobal(mean, std)
end


-- create model, loss function and training algorithm
network = create_network(params.arch)
embedd_network = network:clone('weight', 'bias')
network:add( nn.L2Norm() )
network:add( nn.LogSoftMax() )

-- gdsgd:get(1)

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

function testNetworkOnExample(network, embedd_network, criterion, embedd_criterion, example, do_forward)

      if do_forward then
          network:forward(example.input)
      end
      
      -- check classification (loss and error)
      local pred = network.output 
      local crt = criterion:forward(pred, example.category)
      _, pred = lab.max(pred)
      pred = pred[1]

      local err = 0
      if pred ~= example.category then
         err = 1
      end

      -- check angle
      local embedd_layer = network:get(network:size()-2)
      local vec = embedd_layer.output:select(2, example.category)
      local diffang = math.abs(example.azimuth - (angle(vec[1], vec[2]) % 180))
      local ang = math.min(diffang, 360-diffang)

      -- check embedding
      local y = {example.category, example.reference_vector}
      local emb_crt = embedd_criterion:forward(embedd_layer.output, y)

        
      return err, crt, emb_crt, ang
end

function testNetworkOn(network, embedd_network, criterion, embedd_criterion, dataset)
   local acc_err = 0
   local acc_crt = 0
   local acc_emb_crt = 0
   local acc_ang = 0 

   for i=1,dataset:size() do
      local example = dataset[i]

      local err, crt, emb_crt, ang = testNetworkOnExample(network, embedd_network, criterion, embedd_criterion, example, true)
        
      acc_err = acc_err + err
      acc_crt = acc_crt + crt
      acc_emb_crt = acc_emb_crt + emb_crt
      acc_ang = acc_ang + ang


   end

   local N = dataset:size()
   return 100*acc_err/N, acc_crt/N, acc_emb_crt/N, acc_ang/N
end


function init_records()

    stats = {
        { name="err",       format_str="%s classification error %.2f"}, 
        { name="crt",       format_str="%s classification criterion %.2f"},
        { name="emb-crt",   format_str="%s embedding criterion %.2f"},
        { name="ang",       format_str="%s angle average error %.2f"}
    }

    datasets = {
        {ref=trainDataset, name="train", updatefreq = 1},
        {ref=validDataset, name="valid", updatefreq = params.freqval},
        {ref=testDataset, name="test",   updatefreq = params.freqtest}
    }

    records = {}

    for d=1,#datasets do
        records[d] = {}
        for i=1,#stats do
            records[d][i] = {}
            local filename = datasets[d].name .. "-" .. stats[i].name
            records[d][i].file = torch.DiskFile(rundir .. "/" .. filename, 'w')
        end
    end


end

function save_to_disk(object, filepath)

        print ("Saving to " .. filepath )
        local file = torch.DiskFile(filepath, 'w'):binary()
        file:writeObject(object)
        file:close()
end

do 
    local epoch = 0
    local min_valid_error = 100
    local min_test_error  = 100

    function update_records()

        epoch = epoch + 1

        for d=1,#datasets do
            if datasets[d].ref ~= trainDataset then -- hack: train statistic are computed during training
                local r = records[d]
                r[1].v, r[2].v, r[3].v, r[4].v = testNetworkOn(network, embedd_network, criterion, embedd_criterion, datasets[d].ref)
            end
        end
        print( "Epoch " .. epoch)
        for d=1,#datasets do
            if (epoch % datasets[d].updatefreq == 0) then
                for i=1,#stats do
                    local record = records[d][i]
                    print(string.format(stats[i].format_str, datasets[d].name, record.v))
                    record.file:writeDouble(record.v)
                    record.file:synchronize()
                end
            end
        end 
        
        save_to_disk(network, rundir .. '/model_last.net')      

        local valid_error = records[2][1].v
        local test_error = records[3][1].v

        if valid_error < min_valid_error then 
            save_to_disk(network, rundir .. '/model_best_valid.net')
            min_valid_error = valid_error
        end

        if test_error < min_test_error then 
            save_to_disk(network, rundir .. '/model_best_test.net')
            min_test_error = test_error
        end
    end
end

function close_records()

    for d=1,#datasets do
        for i=1,#stats do
            records[d][i].file:close()
        end
    end

end


-- train model

init_records()

local shuffle_idx = lab.randperm(trainDataset:size())
for iter=1,params.iter do

    -- set train accumulators to zero (consequence of the speed up hack for training) 
    for i=1,#stats do records[1][i].v = 0 end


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
            local y = {example.category, example.reference_vector}

            embedd_criterion:forward(embedd_network:forward(example.input), y)
            local grad_criterion = embedd_criterion:backward(embedd_network.output, y)

            embedd_network:zeroGradParameters()
            embedd_network:backward(example.input, grad_criterion)
            embedd_network:updateParameters(params.lr/params.euf) -- embedd_network.output[1]:size(1))
        end

      -- hacks: train statistics are computed during training
      -- disadvantages: ugly, error prone, breaks encapsulation, just an approximation (network state changes during training)
      -- advantages: faster
      local err, crt, emb_crt, ang = testNetworkOnExample(network, embedd_network, criterion, embedd_criterion, example, false)
      records[1][1].v = records[1][1].v + 100*err/trainDataset:size()
      records[1][2].v = records[1][2].v + crt /trainDataset:size()
      records[1][3].v = records[1][3].v + emb_crt/trainDataset:size()
      records[1][4].v = records[1][4].v + ang/trainDataset:size()
        
      

    end

    update_records()

end

close_records()

