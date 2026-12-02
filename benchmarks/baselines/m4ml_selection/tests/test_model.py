import unittest

import torch
from flwr.app import ArrayRecord
from flwr.proto.message_pb2 import PullObjectResponse, PushObjectRequest
from torch import nn

from quickstart_docker.task import Net, train


class ResNetModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_flower_array_roundtrip_and_prediction(self):
        for channels, classes in ((3, 100), (1, 10)):
            with self.subTest(channels=channels, classes=classes):
                original = Net(num_classes=classes, in_channels=channels)
                state = ArrayRecord(original.state_dict()).to_torch_state_dict()
                restored = Net(
                    num_classes=state["fc2.weight"].shape[0],
                    in_channels=state["conv1.weight"].shape[1],
                )
                restored.load_state_dict(state)
                original.eval()
                restored.eval()
                images = torch.randn(2, channels, 32, 32)
                with torch.no_grad():
                    expected = original(images)
                    actual = restored(images)
                self.assertEqual(tuple(actual.shape), (2, classes))
                torch.testing.assert_close(actual, expected)
                self.assertFalse(any(isinstance(module, nn.BatchNorm2d) for module in restored.modules()))

    def test_training_updates_model(self):
        model = Net(num_classes=100, in_channels=3)
        before = model.fc2.weight.detach().clone()
        batches = [{"data": torch.randn(2, 3, 32, 32), "label": torch.tensor([2, 7])}]
        loss = train(model, batches, epochs=1, lr=0.001, device=torch.device("cpu"))
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertFalse(torch.equal(before, model.fc2.weight))

    def test_flower_objects_fit_middleware_grpc_limit(self):
        record = ArrayRecord(Net(num_classes=100).state_dict())
        objects = [record]
        for obj in objects:
            objects.extend((obj.children or {}).values())
        for obj in objects:
            content = obj.deflate()
            push = PushObjectRequest(
                object_id="a" * 64, session_id="b" * 64, object_content=content,
            )
            pull = PullObjectResponse(
                object_found=True, object_available=True, object_content=content,
            )
            self.assertLess(push.ByteSize(), 16 * 1024 * 1024)
            self.assertLess(pull.ByteSize(), 16 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
