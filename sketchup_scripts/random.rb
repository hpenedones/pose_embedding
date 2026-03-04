require 'sketchup.rb'
require 'get_view.rb'
require 'list_points.rb'

dir = "/Users/dgrangier/Desktop/skp/"
#modelfile = '/Users/dgrangier/Desktop/skp/LC2.skp'
modelfile = dir + 'furniture_and_electrical_goods/12cae0fa5180fce64b7366b9d17acf07.skp'
outputdir = dir + 'LC2_random'
stylefile_w = dir + 'Whitish.style'
stylefile_p = dir + 'Pinkish.style'

# load model
status = Sketchup.open_file modelfile

# load style
styles = Sketchup.active_model.styles
styles.add_style(stylefile_w, false)
styles.add_style(stylefile_p, false)

# target
v = GetView.new
v.part_exposed = 0.75
drange = v.getDistRange(10000)
drange[1] = drange.max
puts drange[1], drange[2]
zrange = ["-20cm".to_l.to_f, "20cm".to_l.to_f]
plist = ListPoints.new() 

# rotate the model
n = 1
for i in ( 0..(n - 1) )
	v.distance = drange[0] + (drange[1] - drange[0]) * rand()
	v.angle = (1 - 2*rand()) * Math::PI
	xrange = v.getXShiftRange
	v.x_shift = (1 - 2 * rand()) * xrange
	v.z_shift = zrange[0] + (zrange[1] - zrange[0]) * rand() 
	v.setView
	out = outputdir + "/output_%04d" % i
  styles.selected_style=styles["Pinkish"]
	v.saveView(out + ".pink.png")
	styles.selected_style=styles["Whitish"]
	v.saveView(out + ".white.png")
	v.saveCam(out + ".cam")
	plist.updateView()
	plist.savePoints(out + ".pts")
end

# close sketchup
Process.kill("KILL",Process.pid)
