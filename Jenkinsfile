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
                sh '''
                    set -eu
                    php -r 'exit(PHP_VERSION_ID >= 80300 && extension_loaded("gd") ? 0 : 1);'
                    log=$(mktemp)
                    trap 'rm -f "$log"' EXIT
                    for test in tests/test_*.php; do
                        echo "$test"
                        php -d error_reporting=-1 "$test" >"$log" 2>&1 || { cat "$log"; exit 1; }
                        cat "$log"
                        if grep -Eiq 'Fatal error:|Warning:|Deprecated:|Notice:|\\[WARN\\]|\\bFAIL\\b|❌|ERROR:|failed( assertions)?:[[:space:]]*[1-9]|V2: not_run' "$log"; then
                            exit 1
                        fi
                    done
                    php tests/sample.php
                    php examples/code_language_detection/test.php
                    php examples/image_compression/test.php --full
                '''
            }
        }
        stage('Train') {
            steps {
                sh 'php examples/digit_recognition/train_digits.php'
                sh 'php examples/digit_recognition/recognize_digit.php'
                dir('examples/letter_recognition') {
                    sh 'php letter_recognition.php'
                    sh 'php check_accuracy.php'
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
