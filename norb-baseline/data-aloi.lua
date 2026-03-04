require('torch')
require('lab')
dofile('../includes/utilities.lua')

local path = 'data/amsterdam/'

-- sampling with reposition (therefore there can be repeated samples)
function subsample_dataset(data, y, info, factor)
    assert (y:size(1) == data:size(4))

    local new_size = y:size(1)/factor
    local new_data = torch.ByteTensor(data:size(1), data:size(2), data:size(3), new_size)
    local new_y = torch.IntTensor(new_size)
    local new_info = torch.IntTensor(new_size)

    for i=1,new_size do
        local index = 1 + random.random() % y:size(1) 
        new_data:select(4,i):copy(data:select(4,index))
        new_y[i] = y[index]
        new_info[i] = info[index]
    end
    return new_data, new_y, new_info
end

function subsample_dataset_property(data, y, info, has_property)
    assert (y:size(1) == data:size(4))

    local new_size = 0
    for t=1,data:size(4) do
        if has_property(info[t], y[t]) then
            new_size = new_size + 1
        end
    end
    print('now playing with ' .. new_size .. ' samples')

    local new_data = torch.ByteTensor(data:size(1), data:size(2), data:size(3), new_size)
    local new_y = torch.IntTensor(new_size)
    local new_info = torch.IntTensor(new_size)

    new_size = 0
    for i=1,data:size(4) do
        if has_property(info[i], y[i]) then
            new_size = new_size + 1
            new_data:select(4,new_size):copy(data:select(4,i))
            new_y[new_size] = y[i]
            new_info[new_size] = info[i]
        end
    end
    return new_data, new_y, new_info
end


function loadDataset( maxLoad, subsample_factor, has_property)

    nip = 1 -- nip or 2
    local data = load_from_disk(path .. 'aloi-dat.mat')
    local y    = load_from_disk(path .. 'aloi-cat.mat')
    local info = load_from_disk(path .. 'aloi-info.mat')

    if subsample_factor > 1 then
        data, y, info = subsample_dataset(data, y, info, subsample_factor)
        collectgarbage()
    end

    if has_property then
        data, y, info = subsample_dataset_property(data, y, info, has_property)
        collectgarbage()
    end



    local nexample = y:size(1)
    local mean = 0
    local std = 1

    assert(y:size(1) == data:size(4))

    if maxLoad and maxLoad > 0 then
        nexample = maxLoad
    end

    local dataset = {data=data; y=y; info=info;}

    function dataset:size()
        return nexample
    end               

    function dataset:normalizeGlobal(mean_, std_)
        if not mean_ or not std_ then
            print('computing mean/variance...')
            local sum = 0
            local sumsum = 0

            local tmp = torch.Tensor(data:size(1), data:size(2), nip)
            for i=1,nexample do
                if nip == 1 then
                    tmp:copy(data:select(4, i):narrow(3, 1, 1))
                else
                    tmp:copy(data:select(4, i))
                end
                sum = sum + tmp:sum()
                sumsum = sumsum + tmp:dot(tmp)
            end
            mean = sum / (nexample * data:size(1)*data:size(2)*nip)
            std = sumsum / (nexample * data:size(1)*data:size(2)*nip) - mean*mean
            std = math.sqrt(std)
            print(mean, std)
            print('...ok')
        else
            mean = mean_
            std = std_
        end

        return mean, std
    end

    function dataset:normalizeLocal(mean_, std_)
        if not mean_ or not std_ then
            print('computing mean/variance...')
            local sum = torch.Tensor(data:size(1), data:size(2), nip)
            local sumsum = torch.Tensor(data:size(1), data:size(2), nip)
            local tmp = torch.Tensor(data:size(1), data:size(2), nip)

            for i=1,nexample do
                if nip == 1 then
                    tmp:copy(data:select(4, i):narrow(3, 1, 1))
                else
                    tmp:copy(data:select(4, i))
                end
                sum:add(tmp)
                tmp:cmul(tmp)
                sumsum:add(tmp)
            end
            mean = sum:div(nexample)
            sumsum:div(nexample)
            tmp:copy(mean)
            tmp:cmul(mean)
            sumsum:add(-1, tmp)
            std = sumsum:sqrt()
            std:apply(function(x)
                if x <= 0 then
                    print('ARG')
                    return 1
                else
                    return x
                end
            end)

            print(mean:mean(), std:mean())
            print(mean:min(), std:min())
            print(mean:max(), std:max())
            print('...ok')
        else
            mean = mean_
            std = std_
        end
        return mean, std

    end

    local counter = 1
    setmetatable(dataset, {__index = function(self, index)
        local input_byte = data:select(4, index)
        local input = torch.Tensor(data:size(1), data:size(2), nip)
        if nip == 1 then
            input:copy(input_byte:narrow(3, 1, 1))
        else
            input:copy(input_byte)
        end
        if tonumber(mean) then
            input:add(-mean)
            input:mul(1/std)
        else
            input:add(-1, mean)
            input:cdiv(std)
        end
        
        local category = y[index] 
        local azimuth  = info[index] % 180 

   
        -- reference vector can now be accessed as any other field of that example
        local reference_vector = torch.Tensor(2) 
        local azimuth_in_radians   = 2*math.pi*(azimuth / 360)
        reference_vector[1] = math.cos(azimuth_in_radians)
        reference_vector[2] = math.sin(azimuth_in_radians)

        counter = counter + 1
        if counter % 1000 == 0 then
            collectgarbage()
        end

        return {input=input, category=category, azimuth=azimuth, reference_vector=reference_vector}   


    end})

    function dataset:getDisplayImages(index)
        
        local input_byte = data:select(4, index)
        local input = torch.Tensor(data:size(1), data:size(2), nip)
        input:copy(input_byte)

        return (input/255)
         
    end


    return dataset
end
