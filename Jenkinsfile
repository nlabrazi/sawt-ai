@Library('nabster-ci') _

def builtDockerShaTags = []

pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    stages {
        stage('Notify start') {
            steps {
                notifyTelegram('started')
                sh 'rm -rf .security-reports'
            }
        }

        stage('CI checks') {
            parallel {
                stage('Backend unit tests') {
                    agent {
                        docker {
                            image 'python:3.12-slim'
                            reuseNode true
                        }
                    }
                    steps {
                        dir('api') {
                            sh '''
                                if [ ! -x .venv/bin/python ]; then
                                    python -m venv .venv
                                fi
                                .venv/bin/python -m pip install --cache-dir /tmp/pip-cache -q -r requirements-test.txt
                                .venv/bin/python -m pytest -c pytest.ini
                            '''
                        }
                    }
                }

                stage('Frontend CI') {
                    agent {
                        docker {
                            image 'node:26'
                            reuseNode true
                        }
                    }
                    steps {
                        npmCi(workingDir: 'ui')
                        dir('ui') {
                            sh 'npm run check'
                            sh 'npm test'
                            sh 'npm run build'
                        }
                    }
                }
            }
        }

        stage('Frontend E2E tests') {
            agent {
                docker {
                    image 'mcr.microsoft.com/playwright:v1.65.2-noble'
                    args '--ipc=host'
                    reuseNode true
                }
            }
            environment {
                CI = 'true'
                HOME = '/tmp'
            }
            steps {
                dir('ui') {
                    sh 'npm run test:e2e'
                }
            }
            post {
                always {
                    archiveArtifacts artifacts: 'ui/playwright-report/**, ui/test-results/**', allowEmptyArchive: true
                }
            }
        }

        stage('Docker build & push') {
            steps {
                script {
                    def apiImage = dockerBuildAndPush(
                        imageName: 'sawt-ai-api',
                        repoName: 'sawt-ai',
                        context: 'api',
                        dockerfile: 'api/Dockerfile',
                        useGithubPackages: false,
                        cleanupLocalShaTag: false
                    )
                    if (apiImage?.shaTag) {
                        builtDockerShaTags.add(apiImage.shaTag.toString().trim())
                    }
                    def uiImage = dockerBuildAndPush(
                        imageName: 'sawt-ai-ui',
                        repoName: 'sawt-ai',
                        context: 'ui',
                        dockerfile: 'ui/Dockerfile',
                        target: 'prod',
                        useGithubPackages: true,
                        cleanupLocalShaTag: false
                    )
                    if (uiImage?.shaTag) {
                        builtDockerShaTags.add(uiImage.shaTag.toString().trim())
                    }
                }
            }
        }

        stage('Security scan') {
            steps {
                script {
                    securityScan(
                        trivyImages: builtDockerShaTags,
                        semgrepConfigs: ['p/owasp-top-ten', 'p/typescript', 'p/python', 'p/dockerfile'],
                        trivySkipDirs: [
                            '**/node_modules',
                            '**/.venv',
                            '**/.nuxt',
                            '**/.output',
                            '**/dist',
                            '**/.cache',
                            'api/evaluation/generated',
                            'ui/playwright-report',
                            'ui/test-results',
                        ]
                    )
                }
            }
        }
    }

    post {
        always {
            script {
                for (def tag in builtDockerShaTags) {
                    withEnv(["NABSTER_DOCKER_CLEANUP_TAG=${tag}"]) {
                        sh 'docker rmi "${NABSTER_DOCKER_CLEANUP_TAG}" >/dev/null 2>&1 || true'
                    }
                }
            }
        }

        success {
            notifyTelegram('success')
        }

        failure {
            notifyTelegram('failed')
        }
    }
}
