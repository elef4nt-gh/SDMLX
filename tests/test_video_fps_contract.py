"""Small mathematical/source handoff checks, not a generated-video benchmark."""
from fractions import Fraction
import unittest
import numpy as np
import torch

from ..ltx2_contract import build_ltx2_video_conditioning
from ..ltx2_runtime import interpolate_rife_frame_array
from ..ltx2_nodes import SDMLXRIFEFrameInterpolate
from ..video_nodes import SDMLXCreateVideo
from ..ltx2_runtime_bootstrap import activate_vendored_ltx2_runtime

activate_vendored_ltx2_runtime()
from ltx_core_mlx.utils.positions import compute_video_positions,compute_audio_token_count


class VideoFPSContractTests(unittest.TestCase):
    def test_conditioning_fps_does_not_create_extra_frames_but_changes_time_coordinates(self):
        outputs=[]
        for fps in (25.,50.):
            text={'type':'ltx2','model_family':'ltx2','text':'test'}
            _,_,latent=build_ltx2_video_conditioning(text, text,width=64,height=128,frames=121,frame_rate=fps,image_strength=1.)
            self.assertEqual(latent['frames'],121)
            self.assertEqual(latent['frame_rate'],fps)
            outputs.append(np.asarray(compute_video_positions(16,2,2,frame_rate=fps)))
        np.testing.assert_array_equal(outputs[0][:,:,0]*.5,outputs[1][:,:,0])
        np.testing.assert_array_equal(outputs[0][:,:,1:],outputs[1][:,:,1:])
        self.assertEqual(compute_audio_token_count(121,25.),121)
        self.assertEqual(compute_audio_token_count(121,50.),60)

    def test_rife_count_export_rate_and_sampled_span(self):
        frames=np.zeros((121,2,2,3),np.float32)
        result=interpolate_rife_frame_array(frames,2,1.,lambda *args:np.zeros((2,2,3),np.uint8))
        self.assertEqual(result.shape[0],241)
        self.assertEqual(SDMLXRIFEFrameInterpolate.RETURN_TYPES,('IMAGE',))
        self.assertEqual(Fraction(121-1,25),Fraction(241-1,50))
        images=torch.from_numpy(result)
        video=SDMLXCreateVideo().create(images,50.,audio_enabled=False)[0].get_components()
        self.assertEqual(video.frame_rate,Fraction(50))
        self.assertIs(video.images,images)


if __name__=='__main__':
    unittest.main()
