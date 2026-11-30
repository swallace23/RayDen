import unittest
from collections import namedtuple
import numpy as np
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
from RayDen.rt import plot_ray_trajectories, plot_horizontal_ray_trajectories

Solution = namedtuple('Solution', 'ts ys')


@unittest.skipIf(plt is None, 'Install RayDen[plotting] for plotting tests')
class PlottingTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_frequency_colors_failed_filter_and_interpolated_landing(self):
        calls=[]
        def tracer(f,h,e,a,T):
            calls.append(f)
            return Solution(np.array([0., .001, .002, .003]),
                (np.array([[0.,0.,10.],[0.,1000.,100.],[0.,2000.,-100.],[0.,3000.,-200.]]),))
        solutions=[dict(elevation_deg=45.,azimuth_deg=90.,target_reached=True),
                   dict(elevation_deg=30.,azimuth_deg=90.,target_reached=False)]
        fig,ax,paths=plot_ray_trajectories(tracer,[3e6,4e6],solutions,receiver_r=[0.,1500.,0.])
        self.assertEqual(calls,[3e6])
        self.assertEqual(len(paths),1)
        np.testing.assert_allclose(paths[0]['position_m'][-1],[0.,1500.,0.])
        self.assertAlmostEqual(paths[0]['time_s'][-1],.0015)
        self.assertAlmostEqual(paths[0]['along_track_km'][-1],1.5)
        self.assertEqual(fig.axes[1].get_ylabel(),'Frequency (MHz)')
        fig.savefig('/tmp/rayden-trajectory-test.png')
        fig,ax,paths=plot_ray_trajectories(tracer,[3e6,4e6],solutions,
            receiver_r=[0.,1500.,0.],include_failed=True)
        self.assertEqual(len(paths),2)
        self.assertEqual(ax.lines[1].get_linestyle(),'--')
        self.assertNotEqual(ax.lines[0].get_color(),ax.lines[1].get_color())

    def test_nan_angles_are_skipped(self):
        def tracer(*args):
            raise AssertionError('Invalid ray should not be traced')
        _,_,paths=plot_ray_trajectories(tracer,[3e6],
            [dict(elevation_deg=np.nan,azimuth_deg=0.,target_reached=False)],
            receiver_r=[1000.,0.,0.],include_failed=True)
        self.assertEqual(paths,[])

    def test_planar_trajectory_is_projected_along_receiver_bearing(self):
        def tracer(*args):
            return Solution(np.array([0., .001, .002]),
                (np.array([[0.,10.],[1000.,100.],[2000.,-100.]]),))
        _,_,paths = plot_ray_trajectories(tracer,[3e6],
            [dict(elevation_deg=45.,azimuth_deg=90.,target_reached=True)],
            receiver_r=[0.,1500.,0.])
        np.testing.assert_allclose(paths[0]['position_m'][-1],[0.,1500.,0.])
        np.testing.assert_allclose(paths[0]['cross_track_km'],0.)

    def test_horizontal_view_preserves_bending_and_interpolates_landing(self):
        calls = []
        def tracer(f,h,e,a,T):
            calls.append(f)
            return Solution(np.array([0.,.001,.002,.003]),
                (np.array([[0.,0.,10.],[-1000.,500.,100.],
                           [-2000.,2000.,-100.],[-3000.,4000.,-200.]]),))
        solutions = [dict(elevation_deg=45.,azimuth_deg=120.,target_reached=True),
                     dict(elevation_deg=40.,azimuth_deg=120.,target_reached=False)]
        fig, existing_ax = plt.subplots()
        returned_fig, ax, paths = plot_horizontal_ray_trajectories(
            tracer,[3e6,4e6],solutions,receiver_r=[-1500.,1250.,0.],
            ax=existing_ax,include_failed=True,tx_label='TX',rx_label='RX')
        self.assertIs(returned_fig,fig)
        self.assertIs(ax,existing_ax)
        self.assertEqual(calls,[3e6,4e6])
        np.testing.assert_allclose(paths[0]['position_m'][-1],[-1500.,1250.,0.])
        np.testing.assert_allclose(ax.lines[0].get_xdata(),[0.,-1.,-1.5])
        np.testing.assert_allclose(ax.lines[0].get_ydata(),[0.,.5,1.25])
        self.assertAlmostEqual(paths[0]['time_s'][-1],.0015)
        np.testing.assert_allclose(paths[0]['east_km'],ax.lines[0].get_xdata())
        np.testing.assert_allclose(paths[0]['north_km'],ax.lines[0].get_ydata())
        np.testing.assert_allclose(ax.collections[1].get_offsets(),[[-1.5,1.25]])
        self.assertEqual(ax.get_aspect(),1.)
        self.assertEqual(ax.get_xlabel(),'East (km)')
        self.assertEqual(ax.get_ylabel(),'North (km)')
        self.assertEqual([text.get_text() for text in ax.texts],['TX','RX'])
        self.assertEqual(ax.lines[1].get_linestyle(),'--')
        self.assertNotEqual(ax.lines[0].get_color(),ax.lines[1].get_color())
        self.assertEqual(fig.axes[1].get_ylabel(),'Frequency (MHz)')

    def test_horizontal_planar_projection_and_filtering(self):
        def tracer(*args):
            return Solution(np.array([0.,.001,.002]),
                (np.array([[0.,10.],[1000.,100.],[2000.,-100.]]),))
        solutions = [dict(elevation_deg=45.,azimuth_deg=45.,target_reached=True),
                     dict(elevation_deg=40.,azimuth_deg=45.,target_reached=False),
                     dict(elevation_deg=np.nan,azimuth_deg=45.,target_reached=False)]
        _,ax,paths = plot_horizontal_ray_trajectories(tracer,[3e6,4e6,5e6],solutions,
            receiver_r=[1500/np.sqrt(2),1500/np.sqrt(2),0.])
        self.assertEqual(len(paths),1)
        np.testing.assert_allclose(ax.lines[0].get_xdata(),ax.lines[0].get_ydata())
        np.testing.assert_allclose(paths[0]['cross_track_km'],0.,atol=1e-12)
