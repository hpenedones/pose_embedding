local ModuloShift, parent = torch.class('nn.ModuloShift', 'nn.Module')

function ModuloShift:__init(n)
	parent.__init(self)
        self.gradInput = {torch.Tensor(), torch.Tensor(1)}
	self.n = n
end

local function mod_shift(input, output, shift, n)
    local dim = input:size(1) 
    local block_size = dim / n
    assert(block_size == math.floor(block_size))

    local shift = shift % n 
	
    if (shift > 0 ) then 
	    
        local size_one = block_size*(n-shift)
        local size_two = block_size*shift
	
	output:narrow(1,size_two+1, size_one):copy(input:narrow(1,1, size_one))
	output:narrow(1,1, size_two):copy(input:narrow(1,size_one+1, size_two))
	
    else
	output:copy(input)
    end

    return output
end    

function ModuloShift:forward(inputs)
    	
    local v = inputs[1]
    local shift = inputs[2]

    self.output:resizeAs(v)
    mod_shift(v, self.output, shift[1], self.n)	

    return self.output
end

function ModuloShift:backward(inputs, gradOutput)

    local v = inputs[1]
    local shift = inputs[2]

    self.gradInput[1]:resizeAs(gradOutput)
    mod_shift(gradOutput, self.gradInput[1], -shift[1] , self.n)
    self.gradInput[2][1] = 0 -- useless

    return self.gradInput
end

function ModuloShift:write(file)
   parent.write(self, file)
   file:writeInt(self.n)
end

function ModuloShift:read(file, version)
  parent.read(self, file)
  self.n = file:readInt()
end
