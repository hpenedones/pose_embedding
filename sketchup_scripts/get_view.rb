require 'sketchup.rb'

class GetView
	attr_accessor :distance, :angle, :z_shift, :x_shift, :part_exposed

	def initialize()
		model = Sketchup.active_model
		bbox = model.bounds
		@target = Geom::Point3d.new(bbox.center)
		@target.z = bbox.min.z + "160cm".to_l

		eye = Geom::Point3d.new(model.active_view.camera.eye)
		eye.z = @target.z
		@distance = eye.distance(@target)

		@distance = [bbox.depth, bbox.width].max
		@distance = @distance * 5

		@angle = 0
		@x_shift = 0
		@z_shift = 0
		@part_exposed = 1
	end

	def getDistRange(min_pix_surface = 20000)
    bbox = Sketchup.active_model.bounds
    c = bbox.center                        # model center
    r = bbox.diagonal / 2.0                # model radius
		r = @part_exposed * r
		vc = Sketchup.active_model.active_view.center  # camera center
 	  fov = Sketchup.active_model.active_view.field_of_view
		sh = vc[1] / 2.0                               # half screen height
		sw = vc[0] / 2.0                               # half screen width
		tan_half = Math::tan(fov / 2.0 * Math::PI / 180)

		# max distance
		min_sr = Math::sqrt((min_pix_surface / Math::PI)) # minimal radius
		dmax = r / (min_sr * tan_half) * sh               # dist corresp to radius
 
		# min distance
		delta_z = @target.z + z_shift - c.z
		# case 1: touch lower part of screen
		dmin_1 = (delta_z + r) / tan_half
		# case 2: touch upper part of screen
		dmin_2 = (r - delta_z) / tan_half
		# case 3: touch left/right part of screen
	  dmin_3 = r / tan_half * sh / sw

		return [dmin_1, dmin_2, dmin_3].max, dmax
	end

	def getXShiftRange(distance = @distance)
    bbox = Sketchup.active_model.bounds
    c = bbox.center                        # model center
    r = bbox.diagonal / 2.0                # model radius
		r = @part_exposed * r
    vc = Sketchup.active_model.active_view.center  # camera center
    fov = Sketchup.active_model.active_view.field_of_view
    sh = vc[1] / 2.0                               # half screen height
    sw = vc[0] / 2.0                               # half screen width
    tan_half = Math::tan(fov / 2.0 * Math::PI / 180)
		
		return sw / sh * distance * tan_half - r
	end

	def setView()
		tget = Geom::Point3d.new(@target)
		tget.x = tget.x + (@x_shift * Math::sin(@angle + Math::PI/2))
		tget.y = tget.y + (@x_shift * Math::cos(@angle + Math::PI/2))
		tget.z = tget.z + z_shift		
		
		eye = Geom::Point3d.new(tget)
		eye.x = eye.x + (@distance * Math::sin(@angle))
		eye.y = eye.y + (@distance * Math::cos(@angle))

		up = Geom::Vector3d.new(0, 0, 1)
		view = Sketchup.active_model.active_view 	
		view.camera.set(eye, tget, up)
		view.show_frame
	end

	def saveView(destfile)
		view = Sketchup.active_model.active_view
		view.write_image(destfile)
	end

	def saveCam(destfile)
		view = Sketchup.active_model.active_view
		eye = view.camera.eye
		tget = view.camera.target
		bbox = Sketchup.active_model.bounds
		
		file = File.new(destfile, "w")
		file.puts "CAMEYE #{eye.x.to_f}  #{eye.y.to_f} #{eye.z.to_f}\n"
		file.puts "TARGET #{tget.x.to_f}  #{tget.y.to_f} #{tget.z.to_f}\n"
		file.puts "BOXMIN #{bbox.min.x.to_f}  #{bbox.min.y.to_f} #{bbox.min.z.to_f}\n" 
		file.puts "BOXMAX #{bbox.max.x.to_f}  #{bbox.max.y.to_f} #{bbox.max.z.to_f}\n" 
		file.puts "VIEW__ #{@distance} #{@angle} #{@x_shift} #{@z_shift}\n"
	  file.flush
    file.close
	end


end
