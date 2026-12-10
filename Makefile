imageVersion=1.0.1
libraryImageName= mariuscristian/numerous-requirements:${imageVersion}


install:
	uv sync --locked

run-tests:
	uv run --locked pytest

run-benchmark:
	uv run --locked --group examples python ./benchmark/tst.py 1000 100

benchmark:
	@echo uv run --locked --group examples python ./benchmark/tst.py $(filter-out $@,$(MAKECMDGOALS))

library-image:
	docker image build -t ${libraryImageName} .
	docker push ${libraryImageName}


# Pushing an image to gcr instead of dockerhub:
# add tag to docker image
#docker tag <user-name>/<sample-image-name> gcr.io/<project-id>/<sample-image-name>:<tag>
# push image to gcloud container registry
#gcloud docker — push gcr.io/your-project-id/<project-id>/<sample-image-name>:<tag>


%:
	@:
