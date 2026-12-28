# Third-party software and datasets

## Apple app

- [ColmapSparse 0.1.0](https://github.com/lanxinger/colmap-metal/releases/tag/0.1.0)
  provides camera alignment. Keep its [notices](https://github.com/lanxinger/colmap-metal/blob/05f44a0a5b9b22a1e51e18862a9fc23ffb46a2c6/ios/THIRD_PARTY_NOTICES.md)
  and license files in the Swift package resource bundle when distributing the app.
- [Depth Anything V2 Small](https://huggingface.co/apple/coreml-depth-anything-v2-small)
  is an optional Core ML model. The [installer](apple/iOS/install-depth-model.sh)
  downloads the weights separately. See the [model notice](apple/iOS/DepthModels/NOTICE.txt)
  and [Apache 2.0 license](apple/iOS/DepthModels/LICENSE.txt).

## Tools

The Python tools use separately installed packages. See the
[dependency notices](notices/README.md).

## DTU dataset

The [DTU download tool](tools/fetch_dtu_subset.py) retrieves Scan 24 from
a [public mirror](https://huggingface.co/datasets/turandai/gaussian-surfels-dtu).
The [dataset authors](https://roboimagedata.compute.dtu.dk/) request citation
of the related work.

- Rasmus Jensen, Anders Dahl, George Vogiatzis, Engin Tola, Henrik Aanæs.
  *Large Scale Multi-view Stereopsis Evaluation*. CVPR, 2014.
- Henrik Aanæs, Rasmus Jensen, George Vogiatzis, Engin Tola, Anders Dahl.
  *Large-Scale Data for Multiple-View Stereopsis*. IJCV, 2016.
