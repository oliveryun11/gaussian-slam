"""Dataset-free CUDA checks for the tile rasterizer's sampled mode.

Build the vendored extension and run from the repository root with
python -m unittest discover -s tests -v.
"""

import unittest

import numpy as np
import torch
from diff_gaussian_rasterization import GaussianRasterizer

from utils.recon_helpers import setup_camera
from utils.slam_external import build_rotation


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class SampledRasterizerTest(unittest.TestCase):
    def setUp(self):
        # Partial tiles exercise the bounds checks along both image edges.
        self.width, self.height = 37, 35
        camera = setup_camera(
            self.width, self.height,
            [[32, 0, 18], [0, 32, 17], [0, 0, 1]], np.eye(4),
        )
        self.renderer = GaussianRasterizer(
            camera._replace(bg=torch.tensor([0.3, 0.2, 0.1], device="cuda"))
        )
        self.generator = torch.Generator(device="cuda").manual_seed(20)
        means = self.random(64, 3) * 0.7 - 0.35
        means[:, 2] += 2
        self.inputs = {
            "means3D": means,
            "means2D": torch.zeros_like(means),
            "colors_precomp": self.random(64, 3),
            "scales": 0.06 + 0.12 * self.random(64, 3),
            "rotations": torch.nn.functional.normalize(self.random(64, 4), dim=1),
            "opacities": 0.2 + 0.5 * self.random(64, 1),
        }
        for tensor in self.inputs.values():
            tensor.requires_grad_()

    def random(self, *shape):
        return torch.rand(shape, device="cuda", generator=self.generator)

    def test_sampled_outputs_and_gradients_match_full_render(self):
        full_color, full_radii, full_depth = self.renderer(**self.inputs)
        upstream = 2 * self.random(*full_color.shape) - 1
        sparse = self.random(self.width, self.height).T < 0.1
        sparse[:16, :16] = False  # Leave a full tile inactive.
        cases = {
            "all selected": torch.ones_like(sparse),
            "sparse noncontiguous": sparse,
            "none selected": torch.zeros_like(sparse),
        }

        for name, mask in cases.items():
            with self.subTest(mask=name):
                color, radii, depth = self.renderer(**self.inputs, pixel_mask=mask)
                torch.testing.assert_close(color, full_color.masked_fill(~mask, 0), rtol=0, atol=0)
                torch.testing.assert_close(depth, full_depth.masked_fill(~mask, 0), rtol=0, atol=0)
                torch.testing.assert_close(radii, full_radii, rtol=0, atol=0)

                tensors = tuple(self.inputs.values())
                expected = torch.autograd.grad(
                    full_color, tensors, upstream.masked_fill(~mask, 0), retain_graph=True
                )
                # Unselected outputs are constant even with nonzero upstream gradients.
                actual = torch.autograd.grad(color, tensors, upstream)
                for key, gradient, reference in zip(self.inputs, actual, expected):
                    with self.subTest(gradient=key):
                        # CUDA atomic accumulation can change floating-point summation order.
                        torch.testing.assert_close(gradient, reference, atol=3e-4, rtol=1e-4)

    def test_rejects_invalid_pixel_masks(self):
        shape = (self.height, self.width)
        invalid_masks = {
            "dtype": torch.ones(shape, device="cuda"),
            "shape": torch.ones(shape[::-1], device="cuda", dtype=torch.bool),
            "device": torch.ones(shape, dtype=torch.bool),
        }
        for name, mask in invalid_masks.items():
            with self.subTest(mask=name):
                with self.assertRaisesRegex(RuntimeError, "pixel_mask must"):
                    self.renderer(**self.inputs, pixel_mask=mask)

    def check_pixel_render(self, inputs, coverage):
        sparse = self.random(self.width, self.height).T < coverage
        sparse[:16, :16] = False                       # leave a whole tile unsampled
        ids = sparse.flatten().nonzero().squeeze(1).int()
        tile_color, _, tile_depth = self.renderer(**inputs, pixel_mask=sparse)
        pix_color, _, pix_depth = self.renderer(**inputs, pixel_ids=ids)
        torch.testing.assert_close(pix_color, tile_color, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pix_depth, tile_depth, atol=1e-5, rtol=1e-5)
        # Compare the warp-based gradient with the masked tile reference.
        upstream = 2 * self.random(*tile_color.shape) - 1
        tensors = tuple(inputs.values())
        expected = torch.autograd.grad(tile_color, tensors, upstream)
        actual = torch.autograd.grad(pix_color, tensors, upstream)
        for key, gradient, reference in zip(inputs, actual, expected):
            with self.subTest(gradient=key):
                torch.testing.assert_close(gradient, reference, atol=3e-4, rtol=1e-4)

    def test_pixel_render_matches_tile(self):
        self.check_pixel_render(self.inputs, coverage=0.3)

    def test_pixel_render_dense_scene(self):
        # Many fairly opaque Gaussians: tile lists longer than 32, early termination, depth crossing.
        n = 512
        means = self.random(n, 3) * 0.7 - 0.35
        means[:, 2] += 2
        inputs = {
            "means3D": means,
            "means2D": torch.zeros_like(means),
            "colors_precomp": self.random(n, 3),
            "scales": 0.06 + 0.12 * self.random(n, 3),
            "rotations": torch.nn.functional.normalize(self.random(n, 4), dim=1),
            "opacities": 0.6 + 0.35 * self.random(n, 1),
        }
        for tensor in inputs.values():
            tensor.requires_grad_()
        self.check_pixel_render(inputs, coverage=0.3)

    def test_empty_pixel_ids_produce_zero_gradients(self):
        ids = torch.empty(0, device="cuda", dtype=torch.int32)
        color, _, depth = self.renderer(**self.inputs, pixel_ids=ids)
        torch.testing.assert_close(color, torch.zeros_like(color))
        torch.testing.assert_close(depth, torch.zeros_like(depth))
        for gradient in torch.autograd.grad(color.sum(), tuple(self.inputs.values())):
            torch.testing.assert_close(gradient, torch.zeros_like(gradient))

    def test_fused_tracking_pose_matches_autograd(self):
        device = self.inputs["means3D"].device
        world = self.inputs["means3D"].detach().repeat(5, 1)
        world[::10, 2] = -1  # Culled Gaussians still participate in block reductions.
        count = len(world)
        homogeneous = torch.nn.functional.pad(world, (0, 1), value=1)
        quaternion = torch.tensor([[1., .05, -.04, .02]], device=device, requires_grad=True)
        translation = torch.tensor([.04, -.03, .08], device=device, requires_grad=True)
        rotation = build_rotation(torch.nn.functional.normalize(quaternion))[0]
        pose = torch.cat((rotation, translation[:, None]), dim=1)
        means = (pose @ homogeneous.T).T.contiguous()
        fixed_depth_row = torch.tensor([.12, -.08, .99], device=device)
        z = means @ fixed_depth_row + .15
        depth_features = torch.stack((z, torch.ones_like(z), z.square()), dim=1)
        mask = self.random(self.height, self.width) < .2
        ids = mask.flatten().nonzero().flatten().int()
        inputs = {
            "means2D": torch.zeros_like(world),
            "scales": torch.full_like(world, .12),
            "rotations": self.inputs["rotations"].detach().repeat(5, 1),
            "opacities": torch.full((count, 1), .25, device=device),
        }
        for features, depth_row in ((self.random(count, 3), None), (depth_features, fixed_depth_row)):
            with self.subTest(depth=depth_row is not None):
                reference, _, _ = self.renderer(**inputs, means3D=means,
                                                colors_precomp=features, pixel_mask=mask)
                fused, _, _ = self.renderer(**inputs, means3D=means.detach(),
                                            colors_precomp=features.detach(), pixel_ids=ids,
                                            pose=pose, world_means=world, depth_row=depth_row)
                upstream = 2 * self.random(*reference.shape) - 1
                expected = torch.autograd.grad(reference, (quaternion, translation), upstream, retain_graph=True)
                actual = torch.autograd.grad(fused, (quaternion, translation), upstream, retain_graph=True)
                for gradient, target in zip(actual, expected):
                    torch.testing.assert_close(gradient, target, atol=1e-3, rtol=3e-4)
