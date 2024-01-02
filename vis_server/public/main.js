
function main() {
    const cy = cytoscape({
        container: document.getElementById('cy'),
        style: [
            {
                selector: 'node',
                style: {
                    'background-color': '#fff',
                    //'label': 'data(id)',
                    label: function(node) {
                        let label = node.data('id');
                        if (typeof node.data('turn') !== 'undefined') {
                            label += ' ' + node.data('turn');
                        }
                        return label;
                    },

                    'color': 'white',
                }
            },
            {
                selector: 'node:selected',
                style: {
                    'background-color': 'blue',
                }
            },
            {
                selector: '.expanded',
                style: {
                    'background-color': 'teal',
                }
            },
            {
                selector: '.expanded:selected',
                style: {
                    'background-color': 'blue',
                }
            },
            {
                selector: 'edge',
                style: {
                    'label': function(node) {
                        let label = node.data('action');
                        if (typeof node.data('q_value') !== 'undefined') {
                            label += '\nq_value: ' + node.data('q_value').toFixed(6);
                        }
                        if (typeof node.data('prior') !== 'undefined') {
                            label += '\nprior: ' + node.data('prior').toFixed(6);
                        }
                        if (typeof node.data('num_visits') !== 'undefined') {
                            label += '\nvisits: ' + node.data('num_visits');
                        }
                        return label;
                    },
                    'width': 3,
                    'text-wrap': 'wrap',
                    'line-color': '#ccc',
                    'target-arrow-color': '#ccc',
                    'target-arrow-shape': 'triangle',
                    'color': 'white',
                }
            }
        ],
        layout: {
            name: 'breadthfirst',
        }
    });
    const socket = io();
    var rootNodeId = '#4_4_4_4_4_4_0_4_4_4_4_4_4_0';
    //let rootNodeId = '#0_1_0_1_0_0_0_0_0_0_2_0_0_1';
    socket.on('data', (data) => {
        switch(data.type) {
            case 'root_id':
                rootNodeId = '#' + data.data.id;
                break;
            case 'add':
                // check if node already exists
                // Assuming 'cy' is your Cytoscape instance
                /*cy.nodes().each(function( node ){
                    console.log(node.id())
                });*/
                console.log('ROOT', rootNodeId);
                try {
                    cy.add(data.data);
                    cy.layout({
                        name: 'breadthfirst', // or any other layout
                        directed: true, 
                        //autofit: false,
                        fit: false,   // whether to fit the viewport to the graph
                        padding: 10, // padding used on fit
                        spacingFactor: 1.1, // spacing between nodes
                        animate: false, // whether to transition the node positions
                        avoidOverlap: true, // prevents node overlap, may overflow boundingBox if not enough space
                        nodeDimensionsIncludeLabels: true, // Excludes the label when calculating node bounding boxes for the layout algorithm
                        roots: rootNodeId, // the roots of the trees
                    }).run();
                } catch(e) {
                    console.log(e);
                    // update node data
                    //cy.$id(data.data.id).data(data.data);
                    //cy.elements().unselect();
                    //cy.elements().select(data.data.id);
                }
                break;
            case 'select':
                //cy.elements().unselect();
                cy.getElementById(data.data.id).select();
                break;
            case 'expand':
                cy.getElementById(data.data.id).addClass('expanded');
                break;
            case 'deselectall':
                cy.elements().unselect();
                break;
            case 'update':
                cy.getElementById(data.data.id).data(data.data);
                break;
            case 'remove':
                cy.remove(data.data);
                break;
            case 'reset':
                cy.elements().remove();
                break;
        }
        //cy.add(data);
    });
}
main();



