local DistanceCriterion, parent = torch.class('nn.DistanceCriterion', 'nn.Module')

function DistanceCriterion:__init(margin)
   parent.__init(self)
   margin=margin or 1
   self.margin = margin 
   self.gradInput = {torch.Tensor(), torch.Tensor(), torch.Tensor()}
   
end 
 
-- tensor a should be more aligned with b than with c
function DistanceCriterion:forward(input)
	
   local a, b, c = input[1], input[2], input[3]

   self.output = math.max(0, self.margin + a:dot(c) - a:dot(b) )
   
   return self.output

end

function DistanceCriterion:backward(input)

  local a, b, c = input[1], input[2], input[3]

  local dist = self.margin + a:dot(c) - a:dot(b)

  if dist < 0 then
     self.gradInput[1]:resizeAs(a):fill(0)
     self.gradInput[2]:resizeAs(a):fill(0)
     self.gradInput[3]:resizeAs(a):fill(0)
  else	
     self.gradInput[1]:resizeAs(a):copy(c):add(-1,b) -- c-b
     self.gradInput[2]:resizeAs(a):copy(a):mul(-1)	 --	 -a
     self.gradInput[3]:resizeAs(a):copy(a)			 --   a
  end
  return self.gradInput 
end


function DistanceCriterion:write(file)
   parent.write(self, file)
   file:writeDouble(self.margin)
end

function DistanceCriterion:read(file)
   parent.read(self, file)
   self.margin = file:readDouble()
end





