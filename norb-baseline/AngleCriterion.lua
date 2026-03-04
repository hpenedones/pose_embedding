local AngleCriterion, parent = torch.class('nn.AngleCriterion', 'nn.Module')

function AngleCriterion:__init(threshold)
   parent.__init(self)
   self.threshold = threshold or 0
end

function AngleCriterion:forward(input,y)
    local label = y[1]
    local a, b = input:select(2, label), y[2]

    self.adotb = a:dot(b)
    self.anorm = a:norm()
    self.bnorm = b:norm()

    self.output = 1 - self.adotb/((self.anorm+self.threshold)*self.bnorm)
    
    return self.output
end


function AngleCriterion:backward(input, y) 
    local label = y[1]
    local a, b = input:select(2, label), y[2]   
    local at = (self.anorm+self.threshold)

    self.gradInput:resizeAs(input)
    self.gradInput:zero()

    self.gradInput:select(2, label):add(-1/(at * self.bnorm), b)
    self.gradInput:select(2, label):add(self.adotb / (at*at*self.anorm*self.bnorm), a)

    return self.gradInput
end
