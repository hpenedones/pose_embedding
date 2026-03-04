require('nn')
require('lab')
-- hugo is testing git
dofile('data.lua')
dofile('CmdLine.lua')
dofile('lush_io.lua')
dofile('L2Norm.lua')
dofile('L2Criterion.lua')
dofile('L1Criterion.lua')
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
cmd:option('-l1crit', false, 'use L1 criterion instead of cosine')
cmd:option('-l2crit', false, 'use L2 criterion instead of cosine')
cmd:option('-arch', 1, '1-cnn 2-mlp')
cmd:option('-nip', 2, '1 or 2 (stereo) planes for input?')
cmd:option('-maxload', -1, 'max number of loaded train examples')
cmd:option('-euf', 1, 'embedding update frequency')
cmd:option('-noembedd', false, 'use or not embedding')
cmd:option('-freqtest', 1, 'number of training epochs between each test set measurement')
cmd:option('-freqval', 1, 'number of training epochs between each validation set measurement')

cmd:option('-nhu1', 10, 'number of hidden units 1')
cmd:option('-nhu2', 25, 'number of hidden units 2')
cmd:option('-nhu3', 100, 'number of hidden units 3')
cmd:option('-subs', 1, 'reduce number of samples in the dataset by this factor')
cmd:option('-nooffsets', false, 'align azimuths using correction offsets')
cmd:option('-novalid', false, 'do not use validation dataset')
cmd:option('-notest', false, 'do not use test dataset')
cmd:option('-valinst', 10, 'instance number of object to leave for validation set')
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

function create_network(arch)
   local base_net = nn.Sequential()
   local class_net = nn.Sequential()
   local embedd_net = nn.Sequential()
   
   if arch == 2 then
      
      base_net:add( nn.Reshape(96*96*params.nip) )
      base_net:add( nn.Linear(96*96*params.nip, params.nhu1) )

   elseif arch == 10 then

      base_net:add( nn.SpatialConvolution(params.nip, params.nhu1, 5, 5, 1, 1) )
      base_net:add( nn.SpatialSubSampling(params.nhu1, 2, 2, 2, 2) )
      base_net:add( nn.HardTanh() )
      base_net:add( nn.SpatialConvolution(params.nhu1, params.nhu2, 5, 5, 1, 1) )
      base_net:add( nn.SpatialSubSampling(params.nhu2, 2, 2, 2, 2) )
      base_net:add( nn.HardTanh() )
      base_net:add( nn.SpatialConvolution(params.nhu2, params.nhu3, 6, 6, 1, 1) )
      base_net:add( nn.SpatialSubSampling(params.nhu3, 2, 2, 2, 2) )
      base_net:add( nn.Reshape(params.nhu3*8*8) )
   
  else
      error("unknown architecture")
   end
   
   local dim = base_net.output:size(1)
   base_net:add( nn.HardTanh() )

   -- classification task
   if params.l2 then 
       class_net:add( nn.Linear(dim, 2*5) )
       class_net:add( nn.Reshape(2,5))
       class_net:add( nn.L2Norm() )
   else
       class_net:add( nn.Linear(dim, 5) )
   end
   class_net:add( nn.LogSoftMax() )

   -- pose prediction task
   embedd_net:add( nn.Linear(dim, 2*5) )
   embedd_net:add( nn.Reshape(2,5))
   
   return base_net, class_net, embedd_net
end


--load data
function is_training(info, category)

    if params.novalid or (info[1] + 1 ~= params.valinst) then
        return true
    else
        return false
    end
end

function is_validation(info, category)
    return not is_training(info, category)
end


trainDataset = loadDataset('5x46789x9x18x6x2x96x96-training', params.maxload, params.nip, params.subs, params.nooffsets, is_training)
if params.novalid then
    -- hack: instead of puting if statements everywhere and checking by division by zeros
    -- if we don't care about validation, we will just have a the validation set populated
    -- with a very small subset of the training dataset, so it becomes negligible
    local f = trainDataset:size() / 20
    validDataset = loadDataset('5x46789x9x18x6x2x96x96-training',  params.maxload, params.nip, f*params.subs, params.nooffsets, is_training)
    assert(validDataset:size() > 0)
    print "no validation"
else
    validDataset = loadDataset('5x46789x9x18x6x2x96x96-training', params.maxload, params.nip, params.subs, params.nooffsets, is_validation)
end    

local ft = 1 -- no subsampling for testing
if params.notest then 
    ft = 24300 / 100 
end
testDataset  = loadDataset('5x01235x9x18x6x2x96x96-testing',  params.maxload, params.nip, ft, params.nooffsets, nil) 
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
base_network, class_network, embedd_network = create_network(params.arch)

criterion = nn.ClassNLLCriterion()
if params.atan2 then
   print('using atan2 criterion')
   embedd_criterion = nn.Atan2Criterion()
elseif params.l1crit then
   embedd_criterion = nn.L1Criterion()
elseif params.l2crit then
   embedd_criterion = nn.L2Criterion()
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


function testNetworkOnExample(base_network, class_network, embedd_network, criterion, embedd_criterion, example, do_forward)

      if do_forward then
          base_network:forward(example.input)
          class_network:forward(base_network.output)
          embedd_network:forward(base_network.output)
      end
      
      -- check classification (loss and error)
      local pred = class_network.output 
      local crt = criterion:forward(pred, example.category)
      _, pred = lab.max(pred)
      pred = pred[1]

      local err = 0
      if pred ~= example.category then
         err = 1
      end

      -- check angle
      local vec = embedd_network.output:select(2, example.category)
      local diffang = math.abs(example.azimuth - (angle(vec[1], vec[2]) % 180))
      local ang = math.min(diffang, 360-diffang)

      -- check embedding
      local y = {example.category, example.reference_vector}
      local emb_crt = embedd_criterion:forward(embedd_network.output, y)

        
      return err, crt, emb_crt, ang
end

function testNetworkOn(base_network, class_network, embedd_network, criterion, embedd_criterion, dataset)
   local acc_err = 0
   local acc_crt = 0
   local acc_emb_crt = 0
   local acc_ang = 0 

   for i=1,dataset:size() do
      local example = dataset[i]

      local err, crt, emb_crt, ang = testNetworkOnExample(base_network, class_network, embedd_network, criterion, embedd_criterion, example, true)
        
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
                r[1].v, r[2].v, r[3].v, r[4].v = testNetworkOn(base_network, class_network, embedd_network, criterion, embedd_criterion, datasets[d].ref)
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

        -- base network
        local total_grad_loss
        base_network:forward(example.input)

        -- classification
        class_network:forward(base_network.output)
        criterion:forward(class_network.output, example.category)

        if not params.noclass then
            local grad_class_loss = criterion:backward(class_network.output, example.category)
            class_network:zeroGradParameters()
            total_grad_loss = class_network:backward(base_network.output, grad_class_loss)
            class_network:updateParameters(params.lr)
        end

        -- embedding
        local y = {example.category, example.reference_vector}
        embedd_network:forward(base_network.output)
        embedd_criterion:forward(embedd_network.output, y)
        
        if not params.noembedd then
            local grad_emb_loss = embedd_criterion:backward(embedd_network.output, y)

            embedd_network:zeroGradParameters()
            local grad_embedd_loss = embedd_network:backward(base_network.output, grad_emb_loss)
            embedd_network:updateParameters(params.lr/params.euf) 

            if total_grad_loss then 
                total_grad_loss:add(1/params.euf, grad_embedd_loss)
            else
                total_grad_loss = grad_embedd_loss
            end
        end

        -- base network
        base_network:zeroGradParameters()
        base_network:backward(example.input, total_grad_loss)
        base_network:updateParameters(params.lr)



      -- hacks: train statistics are computed during training
      -- disadvantages: ugly, error prone, breaks encapsulation, just an approximation (network state changes during training)
      -- advantages: faster
      local err, crt, emb_crt, ang = testNetworkOnExample(base_network, class_network, embedd_network, criterion, embedd_criterion, example, false)
      records[1][1].v = records[1][1].v + 100*err/trainDataset:size()
      records[1][2].v = records[1][2].v + crt /trainDataset:size()
      records[1][3].v = records[1][3].v + emb_crt/trainDataset:size()
      records[1][4].v = records[1][4].v + ang/trainDataset:size()
        
      

    end

    update_records()

end

close_records()
