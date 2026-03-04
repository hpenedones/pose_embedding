require 'qtwidget'
require 'qttorch'


local w, h = 600,600
local margin = 200
local win = qtwidget.newimage(w+margin, h+margin)
local coords = torch.Tensor() 
local colors


function draw_pose_paths(dataset, obj, i)
       
        win:setcolor(colors[1][obj], colors[2][obj], colors[3][obj])
	if i == 1 then
               win:moveto(margin/2+ coords[obj][i][1], margin/2+ coords[obj][i][2])
        else
               win:lineto(margin/2+ coords[obj][i][1], margin/2+ coords[obj][i][2])
        end
        
	win:stroke()

end

do

local imgrgba = torch.Tensor(96,96,4)

function draw_images(dataset, obj, i)

      local img = dataset[obj][i][1] * dataset.scaling + dataset.shift
      for j=1,3 do
	 imgrgba:select(3, j):copy(img)
      end
      imgrgba:select(3, 4):map(img, function(pixrgba, pix)
					       if pix == 1 then
 						  return 0
 					       else
 						  return 1
 					       end
 					    end)
	      
      local qtimgrgba = qt.QImage.fromTensor(imgrgba)
              
      win:image(margin/2+ coords[obj][i][1], margin/2+ coords[obj][i][2], 40, 40, qtimgrgba)

end

end

function visualize_embbeding(network, dataset, render_mode, output_filepath)

	coords:resize(#dataset, #dataset[1], 2)

	if not colors then
     		colors = torch.Tensor(3, #dataset)
      		colors:apply(function() return random.uniform(0,1) end)
   	end
	
	for obj=1,#dataset do
		for i=1,#dataset[obj] do	
		coords[obj][i]:copy(network:forward(dataset[obj][i][1]))
		end
	end

	coords:select(3,1,1):add(-coords:select(3,1,1):min()):mul( w/ coords:select(3,1,1):max())
	coords:select(3,2,2):add(-coords:select(3,2,2):min()):mul( h/ coords:select(3,2,2):max())


	win:showpage()
	for obj=1,#dataset do
	   for i=1,#dataset[obj] do
		if (render_mode == 1) then
			draw_images(dataset, obj, i)
		elseif (render_mode == 2) then
			draw_pose_paths(dataset, obj, i)
		else
			print("unknown rendering mode")
		end
	   end
	end
	collectgarbage()

	if (output_filepath ~= nil) then
	   win:write(output_filepath,'PNG')
	end

end


