local ModuloRotationCriterion, parent = torch.class('nn.ModuloRotationCriterion', 'nn.Module')

function ModuloRotationCriterion:__init(margin)
   parent.__init(self)
   margin=margin or 1
   self.margin = margin 
   self.gradInput = {torch.Tensor(), torch.Tensor(), torch.Tensor()}
   self.L = torch.Tensor()
   self.MB = torch.Tensor()
   self.MC = torch.Tensor()
   
end 
 
function ModuloRotationCriterion:forward( outputs, labels)

   local A, B, C = outputs[1], outputs[2], outputs[3]	
   local delta_b, delta_c = labels[1], labels[2]

 --  print(delta_b, delta_c)

   -- this is allocating memory 	
   local AB = A:t() * B
   local AC = A:t() * C

   self.L:resizeAs(AB):fill(0)

   local dim = self.L:size()[1] -- should be a square matrix

   for i=1,dim do
	   for j=1,dim do
		local i_delta_b = 1 + (i+delta_b-1) % dim
		local i_delta_c = 1 + (i+delta_c-1) % dim
		if (i_delta_c ~= j) then 
			self.L[i][j] = math.max(0, self.margin - AB[i][i_delta_b] + AC[i][j] )
		end
	   end
   end
   self.L:mul( 1/(dim*(dim-1)))

 --  print(A,B,C)	

  print ("self.L")
  print (self.L)
   self.output = self.L:sum() 

   return self.output

end

function ModuloRotationCriterion:backward( outputs, labels)

   local A, B, C = outputs[1], outputs[2], outputs[3]	
   local delta_b, delta_c = labels[1], labels[2]

  local dist = self.output -- assumes forward was called before with the same inputs
  local dim = self.L:size()[1] -- should be a square matrix
  
--  if dist < 0 then
     self.gradInput[1]:resizeAs(A):fill(0)
     self.gradInput[2]:resizeAs(B):fill(0)
     self.gradInput[3]:resizeAs(C):fill(0)
-- else
   
   if dist > 0 then 	    
     
     self.MB:resizeAs(self.L):fill(0)
     self.MC:resizeAs(self.L):fill(0)
     
        for i=1,dim do
	   local i_delta_b =  1 + (i+delta_b-1) % dim
	   for j=1,dim do
		if self.L[i][j] > 0 then
			self.MB[i][i_delta_b] = self.MB[i][i_delta_b] - 1
			self.MC[i][j] = self.MC[i][j] + 1
		end
	   end
--	   local f = self.MB[i][i_delta_b]
--	   if ( f < 0) then
--	   	self.MB[i]:mul(-1/f)   -- normalize
--	   	self.MC[i]:mul(-1/f)   -- normalize
  -- 	   end
	end

   self.MB:mul(1 / ((dim)*(dim-1)))
   self.MC:mul(1 / ((dim)*(dim-1)))


   self.gradInput[1] = B * self.MB:t() + C * self.MC:t()
 --  self.gradInput[2] = A * self.MB:t()
 --  self.gradInput[3] = A * self.MC:t()


   -- print(  "self.gradInput[1]" ,  self.gradInput[1] )
   -- print(  "self.gradInput[2]" ,  self.gradInput[2] )
  
  end
  return self.gradInput 
end


function ModuloRotationCriterion:write(file)
   parent.write(self, file)
   file:writeDouble(self.margin)
end

function ModuloRotationCriterion:read(file)
   parent.read(self, file)
   self.margin = file:readDouble()
end





