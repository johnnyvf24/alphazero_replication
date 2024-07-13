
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
                selector: '.unvisited',
                style: {
                    'display': 'none',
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
    //var rootNodeId = '#4_4_4_4_4_4_0_4_4_4_4_4_4_0';
    var rootNodeId = '';
    //let rootNodeId = '#0_1_0_1_0_0_0_0_0_0_2_0_0_1';
    cy.renderer().options.motionBlur = true;
    cy.renderer().options.pixelRatio = 'auto';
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
                } catch(e) {
                    console.log(e);
                    // update node data
                    //cy.$id(data.data.id).data(data.data);
                    //cy.elements().unselect();
                    //cy.elements().select(data.data.id);
                }
                break;
            case 'select':
                // remove unvisited elements
                // Define a collection that includes only visited nodes and their connected edges
                var visitedNodesAndEdges = cy.elements().filter(function(element) {
                    return !element.hasClass('unvisited') && element.isNode() || 
                           (element.isEdge() && !element.source().hasClass('unvisited') && !element.target().hasClass('unvisited'));
                });
                console.log("Applying layout to " + visitedNodesAndEdges.length + " elements");

            
                // Apply the layout to only the visited part of the graph
                var layout = visitedNodesAndEdges.layout({
                    name: 'breadthfirst', // or any other tree layout
                    directed: true,
                    fit: false,
                    autofit: false,
                    padding: 20,
                    spacingFactor: 1.2,
                    animate: false,
                    avoidOverlap: true,
                    nodeDimensionsIncludeLabels: true,
                    roots: rootNodeId, // assuming you have a way to identify the root node(s)
                });
            
                layout.run();
                cy.getElementById(data.data.id).select();
                break;
            case 'expand':
                cy.getElementById(data.data.id).addClass('expanded');
                cy.getElementById(data.data.id).removeClass('unvisited');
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



