pipeline {
    agent any

    parameters {
        string(
            name: 'BRANCH_NAME',
            defaultValue: 'main',
            description: 'Branch to build'
        )
    }

    environment {
        PHP_VERSION = '8.3'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout([
                    $class: 'GitSCM', 
                    branches: [[name: "*/${params.BRANCH_NAME}"]], 
                    userRemoteConfigs: scm.userRemoteConfigs
                ])
            }
        }
        stage('Test') {
            steps {
                dir('tests') {
                    sh 'php test_cell.php'
                    sh 'php test_layer.php'
                    sh 'php test_exceptions.php'
                    sh 'php test_benchmarks.php'
                    sh 'php test_mini_batch.php'
                    sh 'php test_layer_validation.php'
                    sh 'php test_cow_updates.php'
                    sh 'php test_forward_cache.php'
                    sh 'php test_adam_updates.php'
                    sh 'php test_serialization.php'
                    sh 'php test_parameter_gradients.php'
                    sh 'php test_cached_derivatives.php'
                    sh 'php test_bias.php'
                    sh 'php test_sparse_input.php'
                    sh 'php test_text_encoder.php'
                    sh 'php test_example_models.php'
                    sh 'php ../examples/image_compression/test.php --full'
                }
            }
        }
        stage('Train') {
            steps {
                dir('examples/letter_recognition') {
                    sh 'php letter_recognition.php'
                }
            }
        }
    }
    post {
        always {
            echo 'This will always run after the stages.'
        }
        success {
            echo 'This will run only if the pipeline succeeds.'
        }
        failure {
            echo 'This will run only if the pipeline fails.'
        }
    }
}
