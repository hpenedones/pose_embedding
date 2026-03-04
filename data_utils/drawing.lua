function qImg(img)  
	local img = torch.Tensor():resizeAs(img):copy(img)
	img:div(255)
	local qimg = qt.QImage.fromTensor(img)
	return qimg
end

function drawBox(win, x, y, w, h, label)
	win:setfont(qt.QFont{size=15})
  win:setcolor('fuchsia')
  win:rectangle(x, y, w, h)
  win:stroke()
	if label then
		win:moveto(x + w, y + h)
		local label = '___' .. label ..'___'
		local r = win:stringrect(label):totable()
		win:rectangle(r.x, r.y, r.width, r.height)
		win:fill()
		win:setcolor('white')
		win:moveto(x + w, y + h)  
		win:show(label)
		win:stroke()
	end
end
