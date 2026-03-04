require('torch')
require('lab')

local path = 'data/norb-small/'
local azimuth_offsets = {   
        {340,0,20,0,0,0,0,60,0,0},
        {0,0,40,0,0,0,0,0,0,0},
        {180,340,240,280,280,300,300,140,300,280},
        {60,20,40,40,40,40,40,40,20,20},
        {40,60,60,60,60,60,80,60,60,60}
}

-- sampling with reposition (therefore there can be repeated samples)
function subsample_dataset(data, y, info, factor)
    assert (y:size(1) == data:size(4))

    local new_size = y:size(1)/factor
    local new_data = torch.ByteTensor(data:size(1), data:size(2), data:size(3), new_size)
    local new_y = torch.IntTensor(new_size)
    local new_info = torch.IntTensor(4,new_size)

    for i=1,new_size do
        local index = 1 + random.random() % y:size(1) 
        new_data:select(4,i):copy(data:select(4,index))
        new_y[i] = y[index]
        new_info:select(2,i):copy(info:select(2,index))
    end
    return new_data, new_y, new_info
end

function subsample_dataset_property(data, y, info, has_property)
    assert (y:size(1) == data:size(4))

    local new_size = 0
    for t=1,data:size(4) do
        if has_property(info:select(2, t), y[t]) then
            new_size = new_size + 1
        end
    end
    print('now playing with ' .. new_size .. ' samples')

    local new_data = torch.ByteTensor(data:size(1), data:size(2), data:size(3), new_size)
    local new_y = torch.IntTensor(new_size)
    local new_info = torch.IntTensor(4,new_size)

    new_size = 0
    for i=1,data:size(4) do
        if has_property(info:select(2, i), y[i]) then
            new_size = new_size + 1
            new_data:select(4,new_size):copy(data:select(4,i))
            new_y[new_size] = y[i]
            new_info:select(2,new_size):copy(info:select(2,i))
        end
    end
    return new_data, new_y, new_info
end


function loadDataset(type, maxLoad, nip, subsample_factor, nooffsets, has_property)

    nip = nip or 2
    local data = read_lush_tensor(path .. 'smallnorb-' .. type .. '-dat.mat')
    local y    = read_lush_tensor(path .. 'smallnorb-' .. type .. '-cat.mat')
    local info = read_lush_tensor(path .. 'smallnorb-' .. type .. '-info.mat')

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
        -- NORB encodings of data
        local category = y[index]+1
        local instance = info[1][index] + 1
        local elevation= info[2][index] * 5 + 30
        local azimuth  = info[3][index] * 10 
        local light    = info[4][index] + 1

        if not nooffsets then
            azimuth = (azimuth - azimuth_offsets[category][instance]) % 180
        end
   
        -- reference vector can now be accessed as any other field of that example
        local reference_vector = torch.Tensor(2) 
        local azimuth_in_radians   = 2*math.pi*(azimuth / 360)
        reference_vector[1] = math.cos(azimuth_in_radians)
        reference_vector[2] = math.sin(azimuth_in_radians)

        counter = counter + 1
        if counter % 1000 == 0 then
            collectgarbage()
        end

        return {input=input, category=category, light=light, azimuth=azimuth,
                elevation=elevation, instance=instance, reference_vector=reference_vector}   


    end})

    function dataset:getDisplayImages(index)
        
        local input_byte = data:select(4, index)
        local input = torch.Tensor(data:size(1), data:size(2), 2)
        input:copy(input_byte)

        return (input/255)
         
    end

    function dataset:compute_neighbors()

        print('computing neighbors...')

        -- note: the dataset might contain repeated samples, therefore when we create the inverse index
        -- some indexes might be overwritten and therefore the results are slightly different than the
        -- compute_neighbors_slow, which includes (useless) repeated samples
        inverse_index = {}
        for i=1,dataset:size() do
            local s = dataset[i] 
            local key =  s.category .. "_" .. s.instance .. "_" .. s.azimuth .. "_" .. s.elevation .. "_" .. s.light
            inverse_index[key] = i 
        end

        local neighbors = {}
        for t=1,dataset:size() do
            local neighbors_t = {}
            local sample_t = dataset[t]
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




    return dataset
end
