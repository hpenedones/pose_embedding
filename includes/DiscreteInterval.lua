require 'random'
DiscreteInterval = {}

function DiscreteInterval:new(inf, sup, nb_bins, is_modular)
    
    assert(sup > inf)
    assert(nb_bins >0 and nb_bins == math.floor(nb_bins))
    assert(is_modular ~= nil)

    obj = {inf=inf, sup=sup, nb_bins=nb_bins, is_modular=is_modular, length=(sup-inf) }   
   
    setmetatable(obj, self)
    self.__index = self
    return obj
end



function DiscreteInterval:get_bin( real_value )

   if ( not self.is_modular ) then
       assert( self.inf <= real_value and real_value < self.sup)
   else
       real_value = self.inf + (real_value - self.inf) % self.length
   end

   local bin = 1 + math.floor(self.nb_bins* (real_value-self.inf) / self.length) 
   
   return bin
   
end

-- There is finite number of bins <nb_bins> and we want to sample a random bin (uniformly),
-- with the constraint that it is not inside {curr_bin - margin, curr_bin + margin} 
function DiscreteInterval:get_different_bin( curr_bin, margin, total_bins)

   margin = margin or 0
   total_bins = total_bins or self.nb_bins

   local nb_acceptable_bins = total_bins - (1 + 2*margin)
   local shift = (margin + 1) + random.random() % nb_acceptable_bins
   local random_bin  = (curr_bin + shift - 1) % total_bins + 1
   
   return random_bin
end


function DiscreteInterval:get_bin_diff_from_reals( real_a, real_b)

   local half_bin_size = self.length / (2*self.nb_bins)
   
   local real_b = half_bin_size + real_b - real_a

   return self:get_bin(real_b) - 1
end




