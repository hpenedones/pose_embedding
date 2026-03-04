require "sketchup.rb"

MyPoint = Struct.new(:x, :y, :z)

class ListPoints
	attr_accessor :points, :points2d, :zunits, :visibility

	def initialize()
		self.reset()
	end

	def reset()
		@points = []
    @points2d = []
    @zunits = []
    @visibility = []
		entities = Sketchup.active_model.entities
		identity = Geom::Transformation.new()
		stack = [ [entities, identity] ]
		until stack.empty?
			current = stack.pop
			ent = current[0] # entity
			tr  = current[1] # transform
			# process groups and comp instances
			grps = ent.find_all{|e| e.typename == "Group" or e.typename == "ComponentInstance"}
			grps.each{|g| self.processGroup(stack, g, tr) }
			# process faces and edges
			faces = ent.find_all {|e| e.typename == "Face" or e.typename == "Edge" }
			faces.each{|f| self.processFace(@points, f, tr) }
		end
		@points = removeDuplicate(@points)
	end

	def updateView()
    @points2d = listScreenCoords(@points)
    @zunits = listScreenZUnit(@points)
    @visibility = listVisibility(@points)
		return true
	end

	def removeDuplicate(points)
		# remove duplicated points, 2 cm resolution
		c = 1.27 # 1 inches = 1.27 * 2 cm
		points.map!{|p| 
			MyPoint.new((p.x.to_f*c).to_i, (p.y.to_f*c).to_i, (p.z.to_f*c).to_i) 
		}
    points.uniq!
		points.map!{|p|
			Geom::Point3d.new(p.x/c, p.y/c, p.z/c)
		}

    return points
	end

	def processGroup(stack, grp, tr)
		if grp.typename == "Group" then
			grp_ent = grp.entities
		else
			grp_ent = grp.definition.entities
		end
		grp_tr = tr * grp.transformation
		stack.push([grp_ent, grp_tr])
	end

	def processFace(points, face, tr)
    verts = face.vertices
    verts.uniq!

    verts.each do |v|
      pt = v.position
      pt.transform!(tr.to_a) 
      points.push(pt)
    end
	end

	def findBoundingBox()
		xmin = @points.min{|a,b| a.x <=> b.x}.x
		xmax = @points.max{|a,b| a.x <=> b.x}.x
    ymin = @points.min{|a,b| a.y <=> b.y}.y
    ymax = @points.max{|a,b| a.y <=> b.y}.y
    zmin = @points.min{|a,b| a.z <=> b.z}.z
    zmax = @points.max{|a,b| a.z <=> b.z}.z
		return xmin, xmax, ymin, ymax, zmin, zmax
	end

	def listScreenCoords(points)
		view = Sketchup.active_model.active_view 
		return points.map{|x| view.screen_coords(x)}
	end

	def listVisibility(points)
		model = Sketchup.active_model
		eye = model.active_view.camera.eye
		ray = [eye, Geom::Vector3d.new()]
		return points.map{|x| 
			ray[1].set!(x - eye)
			y = model.raytest(ray)
			(not(y.nil?) and (y[0].distance(x) < 1))
		}
	end

	def listDistances(points)
		eye = Sketchup.active_model.active_view.camera.eye
		return points.map{|x| eye.distance(x)}
	end

	def listScreenZUnit(points)
		 view = Sketchup.active_model.active_view
		return points.map{|pt1| 
			pt2 = Geom::Point3d.new(pt1)
			pt2.z += 1 
			sy1 = view.screen_coords(pt1).y
			sy2 = view.screen_coords(pt2).y
			sy1 - sy2
		}
	end

	def test()
		#points = list_points()
		#UI.messagebox("Found points #{points.length()}")				
		#addBalls(points, 5)
		savePoints("/Users/dgrangier/Desktop/skp/temp")
	end

	def addBalls(points, radius)
		pts = points.sort_by{ rand }
		pts = pts.slice!(1, 10)
		pts.each {|x| ball(x, radius) }

		pts2d = listScreenCoords(pts)
		pt = pts[0]
		pt2d = pts2d[0]
		print "v #{pt.x.to_f}  #{pt.y.to_f} #{pt.z.to_f} -> #{pt2d.x.to_f}  #{pt2d.y.to_f}\n"
	end

	def ball(center, radius)
		model = Sketchup.active_model
		group = model.entities.add_group
		entities = group.entities
		numsegs = 24

		model.start_operation("Draw Ball")
		circle1 = entities.add_circle center, [0,1,0], radius, numsegs
		circle2 = entities.add_circle center+[0,0,-2*radius], [0,0,1], 2.0 * radius, numsegs
		face1 = entities.add_face circle1
		face1.followme circle2
		entities.erase_entities circle2
		model.commit_operation
	end

	def box(xmin, xmax, ymin, ymax, zmin, zmax)
    model = Sketchup.active_model
    group = model.entities.add_group
    entities = group.entities

		model.start_operation("Draw Box")		
    pts = []
    pts[0] = [xmin, ymin, zmin]
    pts[1] = [xmax, ymin, zmin]
    pts[2] = [xmax, ymax, zmin]
    pts[3] = [xmin, ymax, zmin]
    base = entities.add_face pts		

		height = zmax - zmin
    height = -height if( base.normal.dot(Z_AXIS) < 0 )
    base.pushpull height
		model.commit_operation
	end

	def savePoints(filename)
		file = File.new(filename, "w")
		for i in ( 0..(@points.length()-1) )
			pt = @points[i]
			pt2d = @points2d[i]
			zu = @zunits[i]
			v = @visibility[i] ? 1 : 0
			file.puts "#{pt.x.to_f}  #{pt.y.to_f} #{pt.z.to_f} #{pt2d.x.to_f} #{pt2d.y.to_f} #{zu.to_f} #{v}\n"
		end
		file.flush
		file.close
	end
end 

sn = "list_points.rb"
unless file_loaded? sn
#  UI.menu("Plugins").add_item(sn) { LPOINTS::test }
  file_loaded sn
end
