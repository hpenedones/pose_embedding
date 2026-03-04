local L2Criterion, parent = torch.class('nn.L2Criterion', 'nn.Module')

function L2Criterion:__init(margin)
    parent.__init(self)
end 

function L2Criterion:forward(input,y)
    local label = y[1]
    local a, b = input:select(2, label), y[2]

    self.output = a:dist(b,2);
    return self.output
end

function L2Criterion:backward(input, y)

    local label = y[1]
    local a, b = input:select(2, label), y[2]   

    self.gradInput:resizeAs(input)
    self.gradInput:zero()

    self.gradInput:select(2, label):add(2, a)
    self.gradInput:select(2, label):add(-2, b)

    return self.gradInput
end


