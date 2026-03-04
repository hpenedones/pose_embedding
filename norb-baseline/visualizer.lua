require 'torch'
require 'nn'
require 'gfx'

dofile('../includes/utilities.lua')
dofile('data.lua')
dofile('lush_io.lua')
dofile('L2Norm.lua')





-- generates a string with n repetitions of string s
function repeats(s, n) 
    return n > 0 and s .. repeats(s, n-1) or "" 
end

-- outputs the names of all the layers of the network net
-- it indents the name according to hierarchy level
function network2text(net, level)

    level = level or 0
    print(repeats("-", level) .. tostring(net) )
    if net.modules then 
        for i=1,#net.modules do
            network2text(net.modules[i], level + 1)
        end
        return     
    end
end

do
    local windows={}

    function draw_network(net, level)

        level = level or 0

        if net.modules then 
            for i=1,#net.modules do
                draw_network(net.modules[i], level + 1)
            end
            return     
        end     

        if (tostring(net) == "nn.SpatialConvolution" or tostring(net) == "nn.SpatialSubSampling") then

            local name =  repeats("-", level) .. tostring(net)
            local width =  net.output:size(1)
            local height =  net.output:size(2)
            local planes = net.output:size(3)
            local pixel_size = 1


            if not windows[net] then
                windows[net] = gfx.Window( width * pixel_size * planes, height * pixel_size, name)
            end
            local win = windows[net]       
            for pl=1,planes do
                local img = net.output:select(3,pl)
                local xpos = width * pixel_size * (pl-1)
                win:blit( ( img - img:min()) / img:max(), pixel_size, xpos, 1) 
            end
        end
        if (tostring(net) == "nn.Linear" or tostring(net) == "nn.LogSoftMax") then

            local name =  repeats("-", level) .. tostring(net)
            local width =  net.output:size(1)
            local pixel_size = 10

            if not windows[net] then
                windows[net] = gfx.Window( width * pixel_size, pixel_size, name)
            end
            local win = windows[net]

            local img = torch.Tensor(net.output:size(1),1)
            img:copy(net.output)
            win:blit( ( img - img:min()) / img:max(), pixel_size) 
        end      

    end
end




do
    local windows = {}
    local WIN_SIZE = 100
    local scaling = 50
    function render2PNG(outputs, filepath, label, ref_vector, image)

        assert(outputs:size(1) == 2)
        local N = outputs:size(2)

        w = gfx.ImageSurface(WIN_SIZE*(N+1), WIN_SIZE)

        local max_norm =  torch.Tensor.max(lab.pow(lab.sum(lab.pow(outputs,2)),0.5))

        for i=1,N do
            local orig_x, orig_y = WIN_SIZE/2 + (i-1)*WIN_SIZE, WIN_SIZE/2
            local delta_x =  scaling * outputs:select(2,i)[1] / max_norm
            local delta_y = -scaling * outputs:select(2,i)[2] / max_norm
            w:line(orig_x, orig_y, orig_x + delta_x, orig_y + delta_y)
            local p = w:dot(orig_x, orig_y)
            p:setPenColor({1,0,0});
        end

        local orig_x, orig_y = WIN_SIZE/2 +(label-1)*WIN_SIZE, WIN_SIZE/2
        local delta_x =  scaling * ref_vector[1]
        local delta_y = -scaling * ref_vector[2]
        local p =w:line(orig_x, orig_y, orig_x + delta_x, orig_y + delta_y)
        p:setPenColor({0,1,0});

        w:blit( image, 1, WIN_SIZE*N, 1) 
        w:writePNG( filepath)

    
    end
end

function render_angles_in_plane(data, npoints)

    local width, height = 400, 400
    local w = gfx.Window(width, height)
    
    local xmin = data:select(2,1):min()
    local xmax = data:select(2,1):max()

    local ymin = data:select(2,2):min()
    local ymax = data:select(2,2):max()


    for i=1,npoints do

        local x = ( data[i][1] - xmin ) * width  / (xmax-xmin) 
        local y = height - ( data[i][2] -ymin)  * height / (ymax-ymin)

       -- local s = string.format("(%.1d,%.1d)", data[i][1], data[i][2])
       -- w:text( s,  x, y)

       local deltax = 10*math.cos(math.pi*data[i][3]/180)
       local deltay = -10*math.sin(math.pi*data[i][3]/180)

       p = w:line(x, y, x + deltax, y+deltay) 
       p = w:dot(x,y)
       p:setPenColor({1,0,0})

     end


end

function main()

    local example_filepath = '/idiap/home/collober/user/hugo/twoplusone/norb-baseline/convo-cosine/experiments,arch=10,lr=0.01,minnorm=1,nhu1=20,nhu2=20,nhu3=20,noembedd=t/model.net'

    network_filepath = arg[1] or example_filepath
    network = load_from_disk(network_filepath)

--   dataset = loadDataset('5x46789x9x18x6x2x96x96-training', -1, 2, 1, false, nil)
     dataset = loadDataset('5x01235x9x18x6x2x96x96-testing', -1, 2, 1, false, nil)
    -- one has to be careful to normalize the data in the same way the model was trained
    local mean, std = dataset:normalizeLocal()


    network2text(network)
    --  draw_network(network)

    local maxpoints = 24300 
    points = torch.Tensor( maxpoints, 4)
    index = 0

    for i=1, maxpoints do 

        --   local image = dataset:getDisplayImages(i):select(3,1)
        --   local filepath = "./images/" .. i .. ".png"
        --    render2PNG(output, filepath, example.category, example.reference_vector, image)


        example = dataset[i]  
        if (example.category == 5 and example.instance==1) then

        network:forward(example.input) 
        output = network:get(12).output
        
        index = index + 1
        points[index][1] = output[1][example.category]
        points[index][2] = output[2][example.category]
        points[index][3] = example.azimuth
        end
       


    end

    render_angles_in_plane(points,index)
end

main()
