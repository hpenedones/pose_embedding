require 'random'

function string.split(str)
  local list = {}
  str:gsub("[%w%.%+%-]+", function(w) table.insert(list, w) end)
  return list
end

function table.apply(t, f)
  for k, v in pairs(t) do
    t[k] = f(v) or v
  end
	return t
end

function math.round(x)
	return math.floor(x + 0.5)
end

function table.shuffle(list)
  for i = 1, #list do
    local j = i + random.random() % (#list + 1 - i)
    list[i], list[j] = list[j], list[i]
  end
end

function table.load(file)
  local list = {}
  for line in io.open(file, 'r'):lines() do table.insert(list, line) end
  return list
end
