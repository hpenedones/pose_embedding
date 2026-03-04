require 'torch'
require 'nn'
require 'gfx'

dofile('utilities.lua')
dofile('../norb-baseline/data.lua')
dofile('../norb-baseline/lush_io.lua')

local example_filepath = '/idiap/user/hpenedo/experiments/norb_nopush_mlp/experiments,arch=2,freqtest=10,lr=0.1,nhu1=100,subs=128/model.net'

local network_filepath = arg[1] or example_filepath

dataset = loadDataset('5x46789x9x18x6x2x96x96-training', -1, 2, 1)

function repeats(s, n) return n > 0 and s .. repeats(s, n-1) or "" end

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

windows={}

function draw_network(net, level)
    	
	level = level or 0
	
	if net.modules then 
		for i=1,#net.modules do
			draw_network(net.modules[i], level + 1)
		end
	   return     
	end     

     --[[   if (tostring(net) == "nn.SpatialConvolution") then
        
		local name =  repeats("-", level) .. tostring(net)
		local width =  net.weight:size(1)
		local height =  net.weight:size(2)
		local inplanes = net.weight:size(3)
		local outplanes = net.weight:size(4)
                local pixel_size = 10

		local win = gfx.Window( width * outplanes * pixel_size, height * inplanes * pixel_size, name)

                for inpl=1,inplanes do
                    for outpl=1,outplanes do
		    	local img = net.weight:select(3,inpl):select(3,outpl)
			local xpos = width * pixel_size * (outpl-1)
			local ypos = height * pixel_size * (inpl-1)
			win:blit( ( img - img:min()) / img:max(), pixel_size, xpos, ypos) 
		    end
                end
	end
	--]]
	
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

network = load_from_disk(network_filepath)

network2text(network)
draw_network(network)

