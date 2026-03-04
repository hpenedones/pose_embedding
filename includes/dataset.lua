require 'random'
require 'torch'

Dataset = {}

function Dataset:new (obj)
    obj = obj or {}   -- create object if user does not provide one
    obj.part_names = obj.part_names or {} 
    setmetatable(obj, self)
    self.__index = self

    return obj
end



function Dataset:numberOfParts()

   return #self
        
end

function Dataset:getPartName(index)

   return self.part_names[index]
        
end

function Dataset:sampleFromPart(part_index)

   local sample_index = 1 + random.random() %  #self[part_index]

   return self[part_index][sample_index]
               
end


function Dataset:getRandomPartIndex()
        
   local part_index = 1 + random.random() % self:numberOfParts()
        
   return part_index

end


function Dataset:getRandomSample()

	local part_index = self:getRandomPartIndex()
	return self:sampleFromPart(part_index)

end



function Dataset:narrowByProperty( has_property )
    
    local new_dataset = Dataset:new()

    local nb_parts = 0
    for part_index=1,#self do
       
	table.insert(new_dataset, {} )
	table.insert(new_dataset.part_names, self.part_names[part_index])
	
        for i=1,#self[part_index] do
           if  has_property(self[part_index][i], part_index, i )  then 
	        table.insert(new_dataset[#new_dataset], self[part_index][i] )
       	   end
        end
    
       if ( #new_dataset[#new_dataset] == 0 ) then -- if no items inserted
          new_dataset[#new_dataset] = nil
	  new_dataset.part_names[#new_dataset.part_names] = nil
       end
    end
    
    return new_dataset     

end


function Dataset:sparsify(fraction_to_keep)

   return self:narrowByProperty( function() return (random.uniform(0,1) < fraction_to_keep) end )

end


function Dataset:selectParts( list_of_parts)

  local keep_part = {}
  for i,v in ipairs(list_of_parts) do
	  keep_part[v] = true
  end

   return self:narrowByProperty( function( sample, part_index, i) 
	   				return keep_part[part_index]
				 end )
    
end


function Dataset:narrowByPartInterval(min_part_index, max_part_index)

    return self:narrowByProperty( function(sample, part_index, i) 
	    			return part_index >= min_part_index and part_index <= max_part_index
				 end )

end



function Dataset:shuffleParts()

for i=#self,2,-1 do
  
  local j = 1 + random.random() % i
  self[i], self[j] = self[j], self[i]
  self.part_names[i], self.part_names[j] =  self.part_names[j], self.part_names[i] 

end

end


function Dataset:apply( some_function )

for i=1,#self do
	for j=1,#self[i] do
		some_function(self[i][j], i, j)
	end
end

end




function Dataset:getMean()

    local dataset_size = 0
   
    local acc = 0
    for p=1,#self do
        dataset_size = dataset_size + #self[p]
        for i=1,#self[p] do
        	acc = acc + self[p][i].data:mean()
       	end	
    end
    
    local mean = acc / dataset_size
    
    return mean

end

function Dataset:getStd(mean)

  local sizes = self[1][1].data:size()
  local tmp = torch.Tensor():resize(sizes[1], sizes[2])
  local dataset_size = 0
   
  local acc = 0
  local mean = mean or self:getMean()

  for p=1,#self do
    dataset_size = dataset_size + #self[p]
    for i=1,#self[p] do
	tmp:copy(self[p][i].data):add(-mean)
	acc = acc + tmp:dot(tmp)
    end
  end	
	
 return math.sqrt(acc/(dataset_size * sizes[1] * sizes[2]  ))	

end

function Dataset:toMosaic(max_nb_cols)

 -- the Window:blit method interprets tensor of size M x N as being an image of width M and height N 
 local mosaic = torch.Tensor( self.img_height * self:numberOfParts() , self.img_width * max_nb_cols ):fill(0)

 local row, col = 1, 1
 
 repeat 
        
        if (self[row][col] ~= nil) then 
   
  	      local mosaic_row = mosaic:narrow(1,1+img_height*(row-1),img_height)
  	      local mosaic_cell   = mosaic_row:narrow(2,img_width*(col-1)+1, img_width);
              mosaic_cell:copy(self[row][col].data)
  
        end
        
        col = col + 1
        if (col > max_nb_cols) then
               col = 1
               row = row + 1
        end
        
 until ( row > self:numberOfParts() )   

 return mosaic

end

function Dataset:visualizePart(part_index)

    local size = self[part_index][1].data:size()
 
    win=gfx.Window(size[1],size[2])
	 	
	for i=1,#self[part_index] do
	    win:blit(self[part_index][i].data)
	 end


end


function Dataset:printInfo()

  print( "# parts = " , #self["part_names"])
  for i=1,#self["part_names"] do
       print(self["part_names"][i], #self[i])
   end

end

function Dataset:load(filepath)

        print ("Loading from " .. filepath )
        local file = torch.DiskFile(filepath, 'r'):binary()

	if file == nil then
		return nil
	end

        local object=file:readObject()
        file:close()
        
        return Dataset:new(object)
end

function Dataset:saveTo(filepath)

        print ("Saving to " .. filepath )
        local file = torch.DiskFile(filepath, 'w'):binary()
        file:writeObject(self)
        file:close()

end


