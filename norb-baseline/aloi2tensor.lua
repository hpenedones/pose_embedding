require 'gfx'
require 'torch'
require 'image'


data_basepath=arg[1]
output_prefix=arg[2]



local nb_objects = 100
local nb_poses = 72

local width, height = 192, 144

local data = torch.ByteTensor( width/2, height/2, 1, nb_objects*nb_poses)
local labels   = torch.IntTensor(nb_objects*nb_poses)
local azimuths = torch.IntTensor(nb_objects*nb_poses)


w = gfx.Window()

function save_to_disk(object, filepath)

        print ("Saving to " .. filepath )
        local file = torch.DiskFile(filepath, 'w'):binary()
        file:writeObject(object)
        file:close()
end


img_small = torch.Tensor(width/2, height/2)

local c = 1
for object_id=1,nb_objects do 
    for azimuth=0,355,5 do 

        image_filepath = object_id .. "/" .. object_id .. "_r" .. azimuth .. ".png"
        img_orig = gfx.loadPNG( data_basepath .. image_filepath,1)

        image.scale(img_orig, img_small, 'simple')
        img_small:mul(255)
        data:select(4,c):copy(img_small)
        labels[c] = object_id
        azimuths[c] = azimuth
        c = c+1
    end
    w:blit(img_small)

    collectgarbage()
end


save_to_disk(data, output_prefix .. "/aloi-dat.mat")
save_to_disk(labels, output_prefix .. "/aloi-cat.mat")
save_to_disk(azimuths, output_prefix .. "/aloi-info.mat")
